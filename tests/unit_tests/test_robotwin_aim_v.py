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


"""CPU checks for the RoboTwin AIM scalar and Pi0.5 conditioning paths."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from rlinf.data.datasets.robotwin_aim import CAMERAS, RoboTwinAimDataset
from rlinf.models.embodiment.openpi import aim_client
from rlinf.models.embodiment.openpi.aim_value import AimValueAdapter


def test_spatial_positions_change_attention():
    adapter = AimValueAdapter(8, 0).eval()
    adapter.gate.data.fill_(1)
    prefix = torch.randn(1, 3, 8)
    keep = torch.ones(1, 3)
    latent = torch.randn(1, 48, 1, 24, 20)
    assert not torch.equal(
        adapter(prefix, keep, latent), adapter(prefix, keep, latent.roll(10, -1))
    )
    latent[0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        adapter(prefix, keep, latent)


def test_mask_and_zero_are_distinct_and_gradients_finite():
    adapter = AimValueAdapter(8, dropout=1.0)
    prefix = torch.randn(2, 3, 8)
    keep = torch.tensor([[True, False, True]] * 2)
    values = torch.zeros(2, 48, 1, 24, 20)
    assert torch.equal(adapter(prefix, keep, values), prefix)
    adapter.gate.data.fill_(0.25)
    assert torch.equal(adapter(prefix, keep, values), prefix)
    result = adapter.eval()(prefix, keep, values)
    assert torch.equal(result[:, 1], prefix[:, 1])
    assert not torch.equal(result[0, 0], prefix[0, 0])
    result.square().mean().backward()
    for param in adapter.parameters():
        assert torch.isfinite(param.grad).all()


@pytest.mark.parametrize("values", [[0.1], [0.1, float("nan")], [-1, 0], [1, 1.1]])
def test_bad_values_fail_closed(values):
    with pytest.raises(ValueError):
        AimValueAdapter(4, 0)(torch.zeros(2, 3, 4), torch.ones(2, 3), values)


def test_cache_and_live_client_share_camera_order(tmp_path, monkeypatch):
    from examples.sft.cache_robotwin_aim_v import cache_episode

    monkeypatch.setenv("AIM_SOURCE", str(tmp_path))
    monkeypatch.setenv("AIM_PYTHON", sys.executable)
    monkeypatch.setattr(aim_client, "__file__", str(tmp_path / "aim_client.py"))
    (tmp_path / "aim_worker.py").write_text(
        """import json, os, sys
import numpy as np
for line in sys.stdin:
    request = json.loads(line)
    with np.load(request["input"]) as data:
        assert np.all(data["wrist"] == 1) and np.all(data["right_wrist"] == 2)
        assert request["tasks"] == ["lift"] * len(data["seed"])
        values = data["primary"][:,0,0,0]
        np.save(request["output"], np.broadcast_to(values[:,None,None,None,None],(len(values),48,1,24,20)).astype(np.float16))
        print("ready",flush=True)
"""
    )
    cache = tmp_path / "scores"
    cache.mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps([3]))
    images = {cam: np.full((3, 4, 4, 3), i, np.uint8) for i, cam in enumerate(CAMERAS)}
    images[CAMERAS[0]][:, 0, 0, 0] = [1, 2, 3]
    np.savez(
        tmp_path / "00003.npz",
        frame_index=[0, 16, 32],
        actions=np.zeros((3, 16, 14)),
        state=np.zeros((3, 14)),
        prompt="lift",
        **images,
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    client = aim_client.AimClient(torch.device("cuda:0"))
    try:
        cache_episode(client, tmp_path, cache, 3, 2)
    finally:
        client.close()
    dataset = RoboTwinAimDataset(tmp_path, cache, 16, dict)
    assert np.all(dataset[2]["aim_value"] == 3)
    path = cache / "00003.npy"
    records = np.load(path)
    records["frame"][-1] += 1
    np.save(path, records)
    with pytest.raises(ValueError, match="mismatch"):
        RoboTwinAimDataset(tmp_path, cache, 16, dict)


def test_pi05_training_and_paired_eval(monkeypatch):
    pytest.importorskip("openpi")
    from openpi.models.model import Observation

    from rlinf.models.embodiment.openpi.openpi_action_model import (
        OpenPi0Config,
        OpenPi0ForRLActionPrediction,
    )

    # Substitute a small differentiable backbone while keeping the real SFT,
    # prefix KV cache construction and predict_action_batch entry points.
    model = OpenPi0ForRLActionPrediction.__new__(OpenPi0ForRLActionPrediction)
    torch.nn.Module.__init__(model)
    model.config = OpenPi0Config(pi05=True, action_horizon=2, aim_value_mode="train")
    model.aim_adapter = AimValueAdapter(8, 0)
    model.aim_client = None
    model.action_out_proj = torch.nn.Linear(8, 32)
    model.gradient_checkpointing_disable = Mock()
    model.gradient_checkpointing_enabled = False
    model._preprocess_observation = lambda obs, train: (
        None,
        None,
        None,
        None,
        obs.state,
    )
    valid = torch.ones(2, 2, dtype=torch.bool)
    model.embed_prefix = lambda *args: (torch.zeros(2, 2, 8), valid, valid)
    model.embed_suffix = lambda *args: (torch.zeros(2, 2, 8), valid, valid, None)
    language = SimpleNamespace(
        config=SimpleNamespace(),
        layers=[
            SimpleNamespace(self_attn=SimpleNamespace(q_proj=model.action_out_proj))
        ],
    )

    def backbone(inputs_embeds, **kwargs):
        prefix, suffix = inputs_embeds
        return (prefix, prefix if suffix is not None else None), None

    model.paligemma_with_expert = SimpleNamespace(
        paligemma=SimpleNamespace(language_model=language), forward=backbone
    )
    state = torch.zeros(2, 32)
    batch = {
        "observation": Observation(images={}, image_masks={}, state=state),
        "actions": torch.zeros(2, 2, 32),
        "aim_value": torch.randn(2, 48, 1, 24, 20),
    }
    loss = model.sft_forward(batch)
    loss.backward()
    assert torch.isfinite(loss) and model.aim_adapter.gate.grad.abs().item() > 0

    model.eval()
    model.aim_adapter.gate.data.fill_(0.5)
    model.obs_processor = lambda obs: {"prompt": ["test", "test"]}
    model.input_transform = lambda *args, **kwargs: {
        "image": {},
        "image_mask": {},
        "state": state,
        "tokenized_prompt": valid.long(),
        "tokenized_prompt_mask": valid,
    }
    model.output_transform = lambda data: data

    def sample(state, prefix, *args, **kwargs):
        return {
            "actions": prefix,
            "chains": prefix,
            "denoise_inds": valid,
            "prev_logprobs": None,
            "prev_values": None,
        }

    model._sample_actions_with_prefix_cache = sample
    factory = Mock()
    factory.return_value.predict.side_effect = [
        batch["aim_value"],
        batch["aim_value"].flip(0),
    ]
    monkeypatch.setattr(aim_client, "AimClient", factory)
    obs = {"aim_value": torch.ones(2)}
    model.config = OpenPi0Config(pi05=True, aim_value_mode="masked")
    masked, _ = model.predict_action_batch(obs, mode="eval")
    factory.assert_not_called()
    assert torch.count_nonzero(masked) == 0
    model.config = OpenPi0Config(pi05=True, aim_value_mode="online")
    first, _ = model.predict_action_batch(obs, mode="eval")
    second, _ = model.predict_action_batch(obs, mode="eval")
    assert factory.return_value.predict.call_count == 2
    assert not torch.equal(first, masked)
    assert not torch.equal(first, second)
    torch.testing.assert_close(first, second.flip(0))


def test_easy_queue_and_resume(tmp_path, monkeypatch):
    import csv

    from examples.sft import run_robotwin_pi05 as queue

    tasks = {"lift": {"limit": 400, "seeds": [101, 201]}}
    assert queue.STEPS == tuple(range(3000, 30001, 3000))
    calls = []

    def evaluate(args, devices):
        target = type(tmp_path)(args[args.index("--output") + 1])
        calls.append(target.name)
        target.mkdir(parents=True, exist_ok=True)
        (target / "lift.json").write_text(json.dumps({"101": True, "201": False}))

    monkeypatch.setattr(queue, "partition", evaluate)
    for _ in range(2):
        queue.sweep(tmp_path, tmp_path, "baseline", ["0"], tasks)
    assert calls == [f"global_step_{step}" for step in queue.STEPS]
    with (tmp_path / "easy/baseline.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10 and all(row["mean_success"] == "0.5" for row in rows)
    target = tmp_path / "easy/baseline/global_step_3000"
    (target / "lift.json").write_text('{"101": true}')
    assert queue.rates(target, tasks) is None
    (target / "lift.json").write_text('{"101": true, "202": false}')
    with pytest.raises(ValueError, match="Invalid outcomes"):
        queue.rates(target, tasks)


def test_queue_prioritizes_baseline_and_pairs_checkpoints(tmp_path, monkeypatch):
    from examples.sft import run_robotwin_pi05 as queue

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    tasks = {f"task-{i}": {} for i in range(50)}
    selection = {
        str(i): {"task": f"task-{i // 50}", "episode": i % 50} for i in range(2500)
    }
    (inputs / "selection.json").write_text(json.dumps(selection))
    (inputs / "manifest.json").write_text(json.dumps(list(range(2500))))
    events = []

    def train(root, use_v, micro):
        name = "aim" if use_v else "baseline"
        events.append(("train", name))
        return root / name

    for key in (
        "RUN_ROOT",
        "ROBOTWIN_PATH",
        "REPO_PATH",
        "EMBODIED_PATH",
        "ROBOTWIN_SFT_INPUTS",
        "ASSETS_PATH",
        "PYTHONPATH",
    ):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(sys, "argv", ["queue"])
    monkeypatch.setattr(queue, "protocol", lambda path: {"tasks": tasks})
    monkeypatch.setattr(queue, "train", train)
    monkeypatch.setattr(
        queue, "sweep", lambda root, path, mode, *args: events.append((mode, path.name))
    )
    monkeypatch.setattr(
        queue, "partition", lambda args, devices: events.append(("cache", len(devices)))
    )
    queue.main()
    assert (tmp_path / "aim_latent_v1/protocol.json").read_bytes() == (
        tmp_path / "protocol.json"
    ).read_bytes()
    assert events == [
        ("train", "baseline"),
        ("baseline", "baseline"),
        ("cache", 2),
        ("train", "aim"),
        ("online", "aim"),
        ("masked", "aim"),
    ]
