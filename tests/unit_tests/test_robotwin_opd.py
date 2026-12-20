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

"""Offline regression tests for RoboTwin OPD completion and publication."""

import csv
import subprocess

import pytest

from examples.embodiment.robotwin_opd import publish, run


def test_matrix_and_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("RUN_ROOT", str(tmp_path))
    assert run.STEPS == (10, 20, 30, 40, 50, 60)
    assert len(set(run.MODELS)) == 54
    assert len({run.checkpoint(tmp_path, m) for m in run.BASES}) == 5
    assert run.checkpoint(tmp_path, "V12M") == run.checkpoint(tmp_path, "V12O")
    assert run.checkpoint(tmp_path, "F_60") == tmp_path / "F/global_step_60"


def test_complete_export(tmp_path, monkeypatch):
    root = tmp_path / "run"
    tasks = [f"task{i}" for i in range(50)]
    run.write(root / "protocol.json", {"tasks": tasks})
    plan = {str(105000 + i): "lift" for i in range(50)}
    for task in tasks:
        run.write(root / "cases" / f"{task}.json", plan)
        for m in run.MODELS:
            run.write(
                root / "easy" / m / f"{task}.json", dict.fromkeys(plan, m == "A_20")
            )
    last = root / "easy/H_60/task49.json"
    run.write(last, dict.fromkeys(list(plan)[:-1], True))
    with pytest.raises(ValueError):
        run.summarize(root, tasks)
    assert not (root / "analysis.md").exists()
    run.write(last, dict.fromkeys(plan, 0))
    with pytest.raises(ValueError):
        run.summarize(root, tasks)
    run.write(last, dict.fromkeys(plan, False))
    for arm in run.TEACHERS:
        for n in range(1, 61):
            run.write(
                root / arm / f"step_{n}.json",
                dict.fromkeys(["loss", "adv_mean", "adv_abs", "grad_norm"], 0),
            )
    (root / "secret.log").write_text("excluded")
    out = tmp_path / "out"
    publish.export(root, out)
    assert run.read(root / "complete.json") == {"models": 54, "episodes": 135000}
    for name, count in [("scores", 54), ("episodes", 135000), ("training", 480)]:
        with (out / f"{name}.csv").open() as f:
            assert sum(1 for _ in csv.DictReader(f)) == count
    remote = tmp_path / "fake.git"
    monkeypatch.setenv("OPD_ID", "test")
    monkeypatch.setattr(publish, "REMOTE", str(remote))
    monkeypatch.delenv("OPD_REMOTE", raising=False)
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.org")
    subprocess.run(["git", "init", "--bare", str(remote)], check=True)
    source = tmp_path / "source"
    subprocess.run(["git", "init", str(source)], check=True)
    subprocess.run(
        ["git", "-C", str(source), "commit", "--allow-empty", "-m", "init"], check=True
    )
    subprocess.run(
        ["git", "-C", str(source), "push", str(remote), "HEAD:refs/heads/main"],
        check=True,
    )
    publish.publish(root)
    first = run.read(root / "published.json")
    publish.publish(root)
    assert first == run.read(root / "published.json")
    files = subprocess.check_output(
        ["git", "-C", str(remote), "ls-tree", "-r", "--name-only", first["commit"]],
        text=True,
    )
    assert "secret.log" not in files and "episodes.csv" in files


def test_training_resume(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("openpi")
    from examples.embodiment.robotwin_opd import worker

    def make_policy(root, name):
        model = torch.nn.Linear(1, 1, bias=False)
        model.weight.data.fill_(1)
        return model

    monkeypatch.setattr(worker, "policy", make_policy)
    visited = []

    def update(student, teacher, arm, step, tasks, client, expert):
        assert not teacher.weight.requires_grad
        if len(visited) == 10 and step == 11 and not getattr(update, "failed", False):
            update.failed = True
            raise RuntimeError("interrupted")
        visited.append(step)
        student.weight.sum().backward()
        return {"loss": 0.0}

    monkeypatch.setattr(worker, "update", update)
    with pytest.raises(RuntimeError, match="interrupted"):
        worker.train(tmp_path, "A", {})
    worker.train(tmp_path, "A", {})
    assert visited == list(range(1, 61))
    files = [run.checkpoint(tmp_path, f"A_{n}") / run.WEIGHTS for n in run.STEPS]
    values = [torch.load(f, weights_only=True)["weight"].item() for f in files]
    assert values[0] < 1 and all(b < a for a, b in zip(values, values[1:]))


def test_aim_teacher_scores_student_chain():
    torch = pytest.importorskip("torch")
    pytest.importorskip("openpi")
    from types import SimpleNamespace

    from rlinf.models.embodiment.openpi.openpi_action_model import (
        OpenPi0ForRLActionPrediction,
    )

    model = OpenPi0ForRLActionPrediction.__new__(OpenPi0ForRLActionPrediction)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        joint_logprob=False,
        noise_method="flow_sde",
        num_steps=5,
        safe_get_logprob=False,
    )
    model.use_vlm_value = False
    model._build_prefix_cache = lambda *args, aim_value: (None, None, aim_value)

    def sample(x, idx, state, mask, cache, *args):
        assert idx.item() == 2 and x.mean().item() == 2
        return x + cache, torch.ones_like(x), torch.zeros(1), None

    model.sample_mean_var_val = sample
    chains = torch.arange(6.0).view(1, 6, 1, 1).expand(1, 6, 32, 14)

    def score(v):
        return model.get_log_prob_value(
            None,
            None,
            None,
            None,
            torch.zeros(1, 32),
            chains,
            torch.tensor([[2] * 5]),
            aim_value=v,
        )[0]

    delta = score(1.0) - score(0.0)
    torch.testing.assert_close(delta, torch.full_like(delta, 0.5))
