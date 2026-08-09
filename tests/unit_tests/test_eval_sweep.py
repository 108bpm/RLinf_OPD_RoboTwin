# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for retained-worker embodied evaluation sweeps."""

import torch
from omegaconf import OmegaConf

from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


def test_load_eval_model_replaces_weights_from_mmap_checkpoint(tmp_path):
    worker = object.__new__(MultiStepRolloutWorker)
    worker.only_eval = True
    worker.cfg = OmegaConf.create({"rollout": {"model": {"model_path": "/student"}}})
    worker.model_cfg = worker.cfg.rollout.model
    worker.hf_model = torch.nn.Linear(3, 2)

    expected_model = torch.nn.Linear(3, 2)
    with torch.no_grad():
        expected_model.weight.fill_(2.5)
        expected_model.bias.fill_(-0.75)
    checkpoint_path = tmp_path / "full_weights.pt"
    torch.save(expected_model.state_dict(), checkpoint_path)

    result = worker.load_eval_model(checkpoint_path=str(checkpoint_path))

    assert result == {
        "model_path": "/student",
        "checkpoint_path": str(checkpoint_path),
    }
    assert torch.equal(worker.hf_model.weight, expected_model.weight)
    assert torch.equal(worker.hf_model.bias, expected_model.bias)
    assert not worker.hf_model.training


def test_load_eval_model_rejects_training_worker():
    worker = object.__new__(MultiStepRolloutWorker)
    worker.only_eval = False

    try:
        worker.load_eval_model()
    except RuntimeError as error:
        assert "eval-only" in str(error)
    else:
        raise AssertionError("Expected a training worker to reject eval weight loading")
