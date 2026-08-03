# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import pytest

pytest.importorskip("regex")
torch = pytest.importorskip("torch")

from rlinf.algorithms.advantages import compute_opd_advantages  # noqa: E402
from rlinf.algorithms.losses import compute_opd_actor_loss  # noqa: E402
from rlinf.config import (  # noqa: E402
    _validate_embodied_routing_batch_size,
    _validate_opd_rollout_offload,
    _validate_opd_training_batch_size,
)


class _Placement:
    def __init__(self, actor_ranks, rollout_ranks):
        self._ranks = {"actor": actor_ranks, "rollout": rollout_ranks}

    def get_hardware_ranks(self, component):
        return self._ranks[component]


def test_opd_advantage_is_teacher_minus_student_logprob():
    """OPD keeps dense token-level reverse-KL rewards without normalization."""
    student = torch.tensor([[[-0.5, -1.0, -1.5, -2.0]]])
    teacher = torch.tensor([[[-0.25, -1.5, -1.0, -2.5]]])

    advantages, returns = compute_opd_advantages(
        prev_logprobs=student,
        teacher_logprobs=teacher,
        loss_mask=torch.ones(1, 1, 1, dtype=torch.bool),
        num_action_chunks=2,
        normalize_advantages=False,
    )

    torch.testing.assert_close(advantages, (teacher - student).reshape(1, 1, 2, 2))
    assert advantages.shape == (1, 1, 2, 2)
    assert returns is None


def test_opd_loss_applies_token_mask_and_detaches_reward():
    """Only valid student tokens contribute gradients to the OPD loss."""
    logprobs = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
    advantages = torch.tensor([[[3.0, 4.0]]], requires_grad=True)
    loss_mask = torch.tensor([[[True, False]]])

    loss, metrics = compute_opd_actor_loss(
        logprobs=logprobs,
        advantages=advantages,
        loss_mask=loss_mask,
        loss_mask_sum=loss_mask,
        max_episode_steps=None,
    )
    loss.backward()

    torch.testing.assert_close(loss, torch.tensor(-3.0))
    torch.testing.assert_close(logprobs.grad, torch.tensor([[[-3.0, 0.0]]]))
    assert advantages.grad is None
    assert metrics["actor/opd_reward"].item() == 3.0
    assert metrics["actor/opd_reverse_kl"].item() == -3.0


def test_opd_rollout_can_stay_resident_on_dedicated_accelerators():
    """Dedicated rollout accelerators do not need CPU offload for OPD."""
    cfg = SimpleNamespace(rollout={"enable_offload": False})

    _validate_opd_rollout_offload(cfg, _Placement(range(5), range(5, 7)))


def test_opd_collocated_rollout_still_requires_offload():
    """A collocated teacher needs rollout GPU memory to be released."""
    cfg = SimpleNamespace(rollout={"enable_offload": False})

    with pytest.raises(AssertionError, match="share accelerators"):
        _validate_opd_rollout_offload(cfg, _Placement(range(5), range(4, 7)))


def test_opd_collocated_resident_teacher_must_be_released_after_scoring():
    """A resident teacher cannot survive into a collocated rollout phase."""
    cfg = SimpleNamespace(
        rollout={"enable_offload": True},
        actor={
            "opd_teacher_device_resident": True,
            "opd_teacher_release_after_scoring": False,
        },
    )

    with pytest.raises(AssertionError, match="release_after_scoring"):
        _validate_opd_rollout_offload(cfg, _Placement(range(7), range(7)))


def test_opd_collocated_teacher_can_use_phase_scoped_residency():
    """Phase-scoped teachers allow all actor and rollout ranks to be collocated."""
    cfg = SimpleNamespace(
        rollout={"enable_offload": True},
        actor={
            "opd_teacher_device_resident": True,
            "opd_teacher_release_after_scoring": True,
        },
    )

    _validate_opd_rollout_offload(cfg, _Placement(range(7), range(7)))


def test_opd_teacher_can_preload_on_cpu_during_rollout():
    """A released CPU teacher may load concurrently with rollout."""
    cfg = SimpleNamespace(
        rollout={"enable_offload": True},
        actor={
            "enable_offload": True,
            "opd_teacher_preload_during_rollout": True,
            "opd_teacher_device_resident": False,
            "opd_teacher_release_after_scoring": True,
        },
    )

    _validate_opd_rollout_offload(cfg, _Placement(range(7), range(7)))


def test_opd_teacher_preload_rejects_device_residency():
    """Preloading to an accelerator would collide with rollout."""
    cfg = SimpleNamespace(
        rollout={"enable_offload": True},
        actor={
            "enable_offload": True,
            "opd_teacher_preload_during_rollout": True,
            "opd_teacher_device_resident": True,
            "opd_teacher_release_after_scoring": True,
        },
    )

    with pytest.raises(AssertionError, match="device_resident=False"):
        _validate_opd_rollout_offload(cfg, _Placement(range(7), range(7)))


def test_opd_rebuilt_rollout_requires_dense_weight_sync():
    """A rebuilt base model cannot consume a patch relative to a released model."""
    cfg = SimpleNamespace(
        rollout={
            "enable_offload": True,
            "release_model_after_generate": True,
        },
        actor={},
        weight_syncer={"type": "patch"},
    )

    with pytest.raises(AssertionError, match="dense bucket weight sync"):
        _validate_opd_rollout_offload(cfg, _Placement(range(7), range(7)))


def test_opd_rebuilt_rollout_accepts_dense_weight_sync():
    """Full bucket sync can restore a newly rebuilt rollout model each step."""
    cfg = SimpleNamespace(
        rollout={
            "enable_offload": True,
            "release_model_after_generate": True,
        },
        actor={},
        weight_syncer={"type": "bucket"},
    )

    _validate_opd_rollout_offload(cfg, _Placement(range(7), range(7)))


def test_opd_rank0_full_cpu_state_accepts_cpu_bucket_sync():
    """Rank-0-only full state gathering feeds CPU bucket transport."""
    cfg = SimpleNamespace(
        rollout={"enable_offload": True},
        actor={"rollout_state_dict_full_cpu": True},
        weight_syncer={
            "type": "bucket",
            "bucket": {"bucket_device": "cpu"},
        },
    )

    _validate_opd_rollout_offload(cfg, _Placement(range(7), range(7)))


def test_opd_rank0_full_cpu_state_rejects_accelerator_bucket():
    """A CPU full state dict must not enter accelerator bucket transport."""
    cfg = SimpleNamespace(
        rollout={"enable_offload": True},
        actor={"rollout_state_dict_full_cpu": True},
        weight_syncer={
            "type": "bucket",
            "bucket": {"bucket_device": "cuda"},
        },
    )

    with pytest.raises(AssertionError, match="bucket_device=cpu"):
        _validate_opd_rollout_offload(cfg, _Placement(range(7), range(7)))


def test_opd_training_batch_accepts_complete_global_batches():
    """The optimized 7-GPU rollout forms three complete global batches."""
    _validate_opd_training_batch_size(
        total_num_envs=56,
        rollout_epoch=9,
        max_steps_per_rollout_epoch=240,
        actions_per_chunk=8,
        global_batch_size=5040,
    )


def test_opd_training_batch_rejects_partial_global_batch():
    """Reject a mismatch before expensive model and environment initialization."""
    with pytest.raises(AssertionError, match="15,360 action-chunk samples"):
        _validate_opd_training_batch_size(
            total_num_envs=64,
            rollout_epoch=8,
            max_steps_per_rollout_epoch=240,
            actions_per_chunk=8,
            global_batch_size=4096,
        )


def test_opd_routing_accepts_ten_env_workers_on_five_actor_accelerators():
    """Fifty envs route evenly across ten env, two rollout, and five actor ranks."""
    _validate_embodied_routing_batch_size(
        total_num_envs=50,
        env_world_size=10,
        rollout_world_size=2,
        actor_world_size=5,
        pipeline_stage_num=1,
        mode="train",
    )


@pytest.mark.parametrize(
    ("total_num_envs", "expected_error"),
    [
        (35, "rollout_world_size"),
        (56, "env-to-actor split count"),
    ],
)
def test_opd_routing_rejects_late_worker_failures(total_num_envs, expected_error):
    """Invalid routing batches fail during config validation, before model loading."""
    with pytest.raises(AssertionError, match=expected_error):
        _validate_embodied_routing_batch_size(
            total_num_envs=total_num_envs,
            env_world_size=7,
            rollout_world_size=2,
            actor_world_size=5,
            pipeline_stage_num=1,
            mode="train",
        )
