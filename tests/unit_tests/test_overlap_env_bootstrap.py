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

import sys
import unittest
from contextlib import nullcontext
from unittest.mock import MagicMock

import torch
from omegaconf import OmegaConf

from rlinf.data.embodied_io_struct import EnvOutput

# Mock gymnasium and rlinf.envs.wrappers before importing EnvWorker
# to avoid ModuleNotFoundError when gymnasium is not installed.
# We do this here at the very top to satisfy functional requirements
# while using # noqa for linter satisfaction if needed.
if "gymnasium" not in sys.modules:
    sys.modules["gymnasium"] = MagicMock()

if "rlinf.envs.wrappers" not in sys.modules:
    sys.modules["rlinf.envs.wrappers"] = MagicMock()

from rlinf.runners.embodied_runner import EmbodiedRunner  # noqa: E402
from rlinf.scheduler.hardware.accelerators.accelerator import AcceleratorType
from rlinf.workers.env.env_worker import EnvWorker  # noqa: E402


class TestOverlapEnvBootstrap(unittest.TestCase):
    def setUp(self):
        self.cfg = OmegaConf.create(
            {
                "env": {
                    "train": {
                        "total_num_envs": 2,
                        "max_steps_per_rollout_epoch": 8,
                        "env_type": "dummy",
                        "auto_reset": True,
                        "video_cfg": {"save_video": False},
                        "max_episode_steps": 10,
                    },
                    "eval": {
                        "total_num_envs": 2,
                        "max_steps_per_rollout_epoch": 8,
                        "env_type": "dummy",
                        "video_cfg": {"save_video": False},
                        "max_episode_steps": 10,
                    },
                },
                "actor": {
                    "model": {
                        "model_type": "dummy",
                        "num_action_chunks": 4,
                        "action_dim": 7,
                    }
                },
                "rollout": {
                    "group_name": "RolloutGroup",
                    "pipeline_stage_num": 1,
                    "collect_transitions": False,
                },
                "runner": {
                    "val_check_interval": -1,
                },
                "algorithm": {
                    "rollout_epoch": 1,
                },
                "cluster": {},
            }
        )

        # Create EnvWorker instance without calling __init__
        self.worker = object.__new__(EnvWorker)

        # Manually set required attributes
        self.worker.cfg = self.cfg
        self.worker._rank = 0
        self.worker._world_size = 1
        self.worker._group_name = "EnvGroup"
        self.worker._timer_metrics = {}
        self.worker.stage_num = 1
        self.worker.train_num_envs_per_stage = 2
        self.worker.n_train_chunk_steps = 2
        self.worker.rollout_epoch = 1
        self.worker.enable_online_lerobot = False
        self.worker.enable_offload = False
        self.worker.train_enable_offload = False
        self.worker.use_training_pipeline = False
        self.worker.collect_transitions = False
        self.worker.enable_rlt = False
        self.worker.collect_prev_infos = True
        self.worker.reward_mode = self.cfg.get("reward", {}).get(
            "reward_mode", "per_step"
        )
        self.worker.history_reward_assign = self.cfg.get("reward", {}).get(
            "history_reward_assign", True
        )
        self.worker._accelerator_type = AcceleratorType.NO_ACCEL
        self.worker._prefetched_train_bootstrap = None

        # Mock env_list
        mock_env = MagicMock()
        self.worker.env_list = [mock_env]

        # Initialize last_obs_list for auto_reset=True
        self.worker.last_obs_list = [{"main_images": torch.zeros(2, 3, 224, 224)}]
        self.worker.last_intervened_info_list = [(None, None)]
        self.worker.only_eval = False
        self.worker.model_cfg = self.cfg.actor.model
        self.worker.train_batch_size = (
            self.cfg.env.train.total_num_envs // self.worker.stage_num
        )
        self.worker.env_decoupled_mode = False
        self.worker.send_to = MagicMock()

    def test_prefetch_consumption(self):
        """Test that prefetched bootstrap is correctly consumed in interact()."""
        rollout_channel = MagicMock()
        input_channel = MagicMock()

        # Mock recv_from to return a dummy RolloutResult
        mock_rollout_result = MagicMock()
        mock_rollout_result.actions = torch.zeros(2, 28)
        mock_rollout_result.bootstrap_values = None
        mock_rollout_result.forward_inputs = {"action": torch.zeros(2, 28)}
        mock_rollout_result.versions = torch.zeros(2, 1)
        mock_rollout_result.intervene_flags = None

        # Patch methods on the instance
        self.worker.recv_from = MagicMock(return_value=mock_rollout_result)
        self.worker.env_interact_step = MagicMock(
            return_value=(
                EnvOutput(
                    obs={"main_images": torch.zeros(2, 3, 224, 224)},
                    dones=torch.zeros(2, 4, dtype=torch.bool),
                    truncations=torch.zeros(2, 4, dtype=torch.bool),
                    terminations=torch.zeros(2, 4, dtype=torch.bool),
                ),
                {},
                {},
            )
        )
        self.worker.send_env_batch = MagicMock()
        self.worker.store_last_obs_and_intervened_info = MagicMock()
        self.worker.finish_rollout = MagicMock()
        self.worker.compute_bootstrap_rewards = MagicMock(
            return_value=torch.zeros(2, 4)
        )
        self.worker.record_env_metrics = MagicMock()

        # 1. Prefetch
        # We need to mock _bootstrap_and_send_train as it's called by prefetch_train_bootstrap
        dummy_bootstrap = [
            EnvOutput(obs={"m": torch.zeros(1)}, dones=torch.zeros(1, 4))
        ]
        self.worker._bootstrap_and_send_train = MagicMock(return_value=dummy_bootstrap)

        self.worker.prefetch_train_bootstrap(rollout_channel)
        self.assertEqual(self.worker._prefetched_train_bootstrap, dummy_bootstrap)

        # 2. Interact (should consume the prefetch)
        import asyncio

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            # Mock send_rollout_trajectories as it's awaited
            self.worker.send_rollout_trajectories = MagicMock(
                return_value=asyncio.Future()
            )
            self.worker.send_rollout_trajectories.return_value.set_result(None)

            loop.run_until_complete(
                self.worker.interact(input_channel, rollout_channel, None, None)
            )
        finally:
            asyncio.set_event_loop(None)
            loop.close()

        self.assertIsNone(self.worker._prefetched_train_bootstrap)
        # Verify that _bootstrap_and_send_train was NOT called during interact
        # (it was only called once during prefetch)
        self.worker._bootstrap_and_send_train.assert_called_once()
        self.assertEqual(self.worker.record_env_metrics.call_count, 2)

    def test_duplicate_prefetch_protection(self):
        """Test that multiple prefetch calls raise RuntimeError."""
        rollout_channel = MagicMock()
        self.worker._bootstrap_and_send_train = MagicMock()

        # First prefetch
        self.worker.prefetch_train_bootstrap(rollout_channel)

        # Second prefetch should raise RuntimeError
        with self.assertRaises(RuntimeError) as cm:
            self.worker.prefetch_train_bootstrap(rollout_channel)

        self.assertIn("A prefetched train bootstrap already exists", str(cm.exception))

    def test_record_env_metrics_appends_values(self):
        """record_env_metrics should append env info tensors as-is."""
        env_metrics = {}

        self.worker.record_env_metrics(
            env_metrics, {"episode_len": torch.tensor([5, 6])}
        )
        self.worker.record_env_metrics(
            env_metrics, {"episode_len": torch.tensor([7, 8])}
        )

        self.assertEqual(len(env_metrics["episode_len"]), 2)
        self.assertTrue(
            torch.equal(env_metrics["episode_len"][0], torch.tensor([5, 6]))
        )
        self.assertTrue(
            torch.equal(env_metrics["episode_len"][1], torch.tensor([7, 8]))
        )

    def test_fresh_run_can_skip_redundant_initial_weight_sync(self):
        """Identical fresh actor and rollout checkpoints do not need a first sync."""
        runner = object.__new__(EmbodiedRunner)
        runner.weight_sync_interval = 1
        runner.cfg = OmegaConf.create(
            {
                "runner": {
                    "skip_initial_weight_sync": True,
                    "resume_dir": None,
                    "ckpt_path": None,
                }
            }
        )

        self.assertFalse(runner._should_sync_rollout_weights(0))
        self.assertTrue(runner._should_sync_rollout_weights(1))

    def test_resume_never_skips_initial_weight_sync(self):
        """A resumed actor must always refresh the rollout replica."""
        runner = object.__new__(EmbodiedRunner)
        runner.weight_sync_interval = 1
        runner.cfg = OmegaConf.create(
            {
                "runner": {
                    "skip_initial_weight_sync": True,
                    "resume_dir": "/tmp/global_step_1",
                    "ckpt_path": None,
                }
            }
        )

        self.assertTrue(runner._should_sync_rollout_weights(0))

    def test_interact_records_metrics_only_on_final_chunk_when_not_auto_reset(self):
        """Non-auto-reset training should record episode metrics only once per rollout epoch."""
        self.worker.cfg.env.train.auto_reset = False
        self.worker.cfg.env.train.ignore_terminations = False
        self.worker.env_list[0].reset.return_value = (
            {"main_images": torch.zeros(2, 3, 224, 224)},
            {},
        )
        self.worker.record_env_metrics = MagicMock()

        rollout_channel = MagicMock()
        input_channel = MagicMock()

        mock_rollout_result = MagicMock()
        mock_rollout_result.actions = torch.zeros(2, 28)
        mock_rollout_result.bootstrap_values = None
        mock_rollout_result.forward_inputs = {"action": torch.zeros(2, 28)}
        mock_rollout_result.versions = torch.zeros(2, 1)
        mock_rollout_result.intervene_flags = None

        self.worker.recv_from = MagicMock(return_value=mock_rollout_result)
        self.worker.env_interact_step = MagicMock(
            return_value=(
                EnvOutput(
                    obs={"main_images": torch.zeros(2, 3, 224, 224)},
                    dones=torch.zeros(2, 4, dtype=torch.bool),
                    truncations=torch.zeros(2, 4, dtype=torch.bool),
                    terminations=torch.zeros(2, 4, dtype=torch.bool),
                ),
                {"episode_len": torch.tensor([1, 2])},
                {},
            )
        )
        self.worker.send_env_batch = MagicMock()
        self.worker.store_last_obs_and_intervened_info = MagicMock()
        self.worker.finish_rollout = MagicMock()
        self.worker.compute_bootstrap_rewards = MagicMock(
            return_value=torch.zeros(2, 4)
        )
        self.worker._bootstrap_and_send_train = MagicMock(
            return_value=[EnvOutput(obs={"m": torch.zeros(1)}, dones=torch.zeros(1, 4))]
        )
        self.worker.send_rollout_trajectories = MagicMock(
            return_value=MagicMock(wait=MagicMock(return_value=None))
        )

        import asyncio

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(
                self.worker.interact(input_channel, rollout_channel, None, None)
            )
        finally:
            asyncio.set_event_loop(None)
            loop.close()

        self.assertEqual(self.worker.record_env_metrics.call_count, 1)


class TestOverlapEnvBootstrapRunner(unittest.TestCase):
    def test_prefetch_starts_before_advantage_computation(self):
        """Reset the next env batch while OPD teacher scoring is running."""
        events = []

        def handle(result=None):
            mocked_handle = MagicMock()
            mocked_handle.wait.return_value = {} if result is None else result
            return mocked_handle

        runner = object.__new__(EmbodiedRunner)
        runner.cfg = OmegaConf.create({"runner": {}})
        runner.max_steps = 2
        runner.global_step = 0
        runner.weight_sync_interval = 1
        runner.overlap_env_bootstrap = True
        runner.preload_opd_teacher = False
        runner.reward = None
        runner.reward_channel = None
        runner.env_channel = MagicMock()
        runner.rollout_channel = MagicMock()
        runner.actor_channel = MagicMock()
        runner.timer = lambda *args, **kwargs: nullcontext()
        runner._should_profile_step = MagicMock(return_value=False)
        runner.update_rollout_weights = MagicMock()
        runner._maybe_eval_and_checkpoint = MagicMock(return_value={})
        runner._log_step_metrics = MagicMock()
        runner._finish_run = MagicMock()

        runner.env = MagicMock()
        runner.env.interact.return_value = handle()

        def prefetch(*args, **kwargs):
            events.append("prefetch")
            return handle()

        runner.env.prefetch_train_bootstrap.side_effect = prefetch

        runner.rollout = MagicMock()
        runner.rollout.generate.return_value = handle()

        runner.actor = MagicMock()
        runner.actor.recv_rollout_trajectories.return_value = handle()

        def compute_advantages():
            events.append("compute_advantages")
            return handle()

        runner.actor.compute_advantages_and_returns.side_effect = compute_advantages
        runner.actor.run_training.return_value = handle()

        runner.run()

        self.assertEqual(
            events[:2],
            ["prefetch", "compute_advantages"],
        )
        runner.env.prefetch_train_bootstrap.assert_called_once()

    def test_rollout_moves_to_device_before_teacher_preload(self):
        """Release rollout CPU pages before loading teachers during rollout."""
        events = []

        def handle(result=None, wait_event=None):
            mocked_handle = MagicMock()

            def wait():
                if wait_event is not None:
                    events.append(wait_event)
                return {} if result is None else result

            mocked_handle.wait.side_effect = wait
            return mocked_handle

        runner = object.__new__(EmbodiedRunner)
        runner.cfg = OmegaConf.create({"runner": {}})
        runner.max_steps = 1
        runner.global_step = 0
        runner.weight_sync_interval = 1
        runner.overlap_env_bootstrap = False
        runner.preload_opd_teacher = True
        runner.reward = None
        runner.reward_channel = None
        runner.env_channel = MagicMock()
        runner.rollout_channel = MagicMock()
        runner.actor_channel = MagicMock()
        runner.timer = lambda *args, **kwargs: nullcontext()
        runner._should_profile_step = MagicMock(return_value=False)
        runner.update_rollout_weights = MagicMock()
        runner._maybe_eval_and_checkpoint = MagicMock(return_value={})
        runner._log_step_metrics = MagicMock()
        runner._finish_run = MagicMock()

        runner.env = MagicMock()
        runner.env.interact.return_value = handle()
        runner.rollout = MagicMock()

        def prepare_rollout():
            events.append("prepare_rollout")
            return handle(wait_event="prepare_rollout_wait")

        runner.rollout.prepare_for_generate.side_effect = prepare_rollout
        runner.rollout.generate.return_value = handle(wait_event="rollout_wait")
        runner.actor = MagicMock()

        def preload_teacher():
            events.append("preload_teacher")
            return handle(wait_event="teacher_wait")

        runner.actor.preload_opd_teacher_model.side_effect = preload_teacher
        runner.actor.recv_rollout_trajectories.return_value = handle()

        def compute_advantages():
            events.append("compute_advantages")
            return handle()

        runner.actor.compute_advantages_and_returns.side_effect = compute_advantages
        runner.actor.run_training.return_value = handle()

        runner.run()

        self.assertLess(
            events.index("prepare_rollout_wait"), events.index("preload_teacher")
        )
        self.assertLess(events.index("preload_teacher"), events.index("rollout_wait"))
        self.assertLess(
            events.index("teacher_wait"), events.index("compute_advantages")
        )


if __name__ == "__main__":
    unittest.main()
