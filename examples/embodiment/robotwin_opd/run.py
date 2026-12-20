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

"""Fixed RoboTwin OPD schedule and fail-closed paired evaluation."""

import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

import yaml

CONFIG = yaml.safe_load(Path(__file__).with_name("experiment.yaml").read_text())
TEACHERS = CONFIG["teachers"]
TRAIN = CONFIG["training"]
EVAL = CONFIG["evaluation"]
if (
    TRAIN["chunks_per_task"] != 20
    or TRAIN["action_chunk"] != 32
    or EVAL["tasks"] != 50
    or EVAL["episodes_per_task"] != 50
    or CONFIG["student"] != "P12"
    or EVAL["primary_step"] != 20
):
    raise ValueError("Unexpected experiment protocol")
BASES = ("P12", "V12M", "P6", "V12O", "P3", "V9M")
STEPS = tuple(range(TRAIN["save_every"], TRAIN["steps"] + 1, TRAIN["save_every"]))
SEED = CONFIG["seed"]
WEIGHTS = "actor/model_state_dict/full_weights.pt"
MODELS = [*BASES, *(f"{a}_{s}" for a in TEACHERS for s in STEPS)]


def checkpoint(root: Path, name: str) -> Path:
    """Locate a frozen SFT or OPD checkpoint."""
    if "_" in name:
        arm, step = name.split("_")
        return root / arm / f"global_step_{step}"
    prior = name.startswith("V")
    prefix = "aim_latent_v1/pi05_aim_v" if prior else "pi05_baseline"
    step = int(name[1:].rstrip("MO")) * 1000
    return Path(os.environ["RUN_ROOT"]) / prefix / "checkpoints" / f"global_step_{step}"


def write(path: Path, obj: object) -> None:
    """Publish JSON by atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def read(path: Path) -> dict:
    """Read a completed JSON file."""
    return json.loads(path.read_text())


def cases(root: Path, task: str) -> dict:
    """Require exactly 50 distinct stable scenarios and fixed instructions."""
    plan = read(root / "cases" / f"{task}.json")
    if len(plan) != 50 or any(
        str(int(k)) != k
        or not EVAL["first_seed"] <= int(k) < 200000
        or not isinstance(v, str)
        or not v.strip()
        for k, v in plan.items()
    ):
        raise ValueError(f"Incomplete scenario table for {task}")
    return plan


def summarize(root: Path, tasks: list[str]) -> None:
    """Validate the entire cross product before computing any scores."""
    if len(set(tasks)) != 50 or len(tasks) != 50:
        raise ValueError("Expected 50 tasks")
    data = {}
    for task in tasks:
        plan = cases(root, task)
        for model in MODELS:
            result = read(root / "easy" / model / f"{task}.json")
            if result.keys() != plan.keys() or any(
                type(v) is not bool for v in result.values()
            ):
                raise ValueError(f"Invalid outcomes: {model} {task}")
            data[model, task] = result
    scores = {}
    with (root / "scores.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "rate", "gains_vs_P12", "losses_vs_P12", *tasks])
        for model in MODELS:
            rates = [sum(data[model, t].values()) / 50 for t in tasks]
            pairs = [
                (data["P12", t][k], v) for t in tasks for k, v in data[model, t].items()
            ]
            scores[model] = sum(b for a, b in pairs) / 2500
            writer.writerow(
                [
                    model,
                    scores[model],
                    pairs.count((False, True)),
                    pairs.count((True, False)),
                    *rates,
                ]
            )
    p = scores["P12"]
    lines = [
        "# RoboTwin Easy 单种子结果",
        "",
        f"初始学生 P12 为 {p:.2%}。共 135,000 个有效回合。下表为相对 P12 的百分点变化。",
        "",
        "|组|教师|教师成功率|10|20（主要）|30|40|50|60|",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, name in TEACHERS.items():
        row = [arm, name or "继续 SFT", f"{scores[name]:.2%}" if name else "—"]
        row.extend(f"{100 * (scores[f'{arm}_{s}'] - p):+.2f}" for s in STEPS)
        lines.append("|" + "|".join(row) + "|")
    lines.extend(["", "以下按点估计判断，单一训练种子无法衡量跨训练种子的稳定性。", ""])
    lines.extend(
        [
            "[完整测评表](scores.csv) · [逐回合记录](episodes.csv) · [训练指标](training.csv) · [实验协议](protocol.json)",
            "",
        ]
    )
    for arm in "ABCD":
        weak = scores[TEACHERS[arm]] < p
        early = scores[arm + "_20"] > p
        late = scores[arm + "_60"] > p
        if not weak:
            lines.append(f"- {arm} 组教师分数不低于学生起点，未满足弱教师前提。")
        else:
            outcome = "高于" if early else "未超过"
            final = "高于" if late else "未超过"
            lines.append(
                f"- {arm} 组满足弱教师前提，第 20 步{outcome}学生起点，第 60 步{final}起点。"
            )
    for control in "BCFGH":
        lines.append(
            f"- 第 20 步 A 相对 {control} 组为 {100 * (scores['A_20'] - scores[control + '_20']):+.2f} 个百分点。"
        )
    (root / "analysis.md").write_text("\n".join(lines) + "\n")
    write(
        root / "complete.json",
        {"models": len(data) // 50, "episodes": sum(map(len, data.values()))},
    )


def launch(root: Path, devices: list[str], jobs: list[tuple[str, str]]) -> None:
    """Run one child per allocated GPU, with bounded retries and progress watchdog."""
    pending = Queue()
    for job in jobs:
        pending.put(job)

    def consume(device):
        while True:
            try:
                phase, job = pending.get_nowait()
            except Empty:
                return
            log = root / f"{phase}_{job}.log"
            for retry in range(4):
                with log.open("a") as stream:
                    cmd = [
                        sys.executable,
                        "-u",
                        str(Path(__file__).with_name("worker.py")),
                        phase,
                        job,
                    ]
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
                    with subprocess.Popen(
                        cmd,
                        env=env,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    ) as proc:
                        start = time.time()
                        while proc.poll() is None:
                            if time.time() - max(start, log.stat().st_mtime) > 7200:
                                os.killpg(proc.pid, 9)
                                break
                            time.sleep(5)
                        code = proc.wait()
                if code == 0 and (root / "done" / f"{phase}_{job}.json").exists():
                    break
                time.sleep(10 * (retry + 1))
            else:
                raise RuntimeError(f"Worker failed, see {log}")

    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(consume, devices))


def main() -> None:
    """Lock the protocol, prepare scenarios, train, evaluate and finally analyze."""
    root = Path(os.environ["OPD_ROOT"])
    root.mkdir(exist_ok=True, parents=True)
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if any(not d for d in devices) or len(devices) != len(set(devices)):
        raise ValueError("Invalid device allocation")
    limits = yaml.safe_load(
        (
            Path(os.environ["ROBOTWIN_PATH"]) / "task_config/_eval_step_limit.yml"
        ).read_text()
    )
    tasks = sorted(limits)
    if len(tasks) != 50:
        raise ValueError("Expected 50 tasks")
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        files = {checkpoint(root, m) / WEIGHTS for m in BASES}
        inputs = Path(os.environ["ROBOTWIN_SFT_INPUTS"])
        files.update(
            inputs / name
            for name in ["selection.json", "norm_stats.json", "manifest.json"]
        )
        files.update([Path(__file__), Path(__file__).with_name("worker.py")])
        hashes = {}
        for path in sorted(files):
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 << 20), b""):
                    h.update(chunk)
            hashes[
                str(path.relative_to(Path(os.environ["RUN_ROOT"])))
                if path.is_relative_to(Path(os.environ["RUN_ROOT"]))
                else path.name
            ] = h.hexdigest()
        plan = {
            "commit": os.environ["OPD_COMMIT"],
            "config": CONFIG,
            "global_batch": 1000,
            "training_steps": TRAIN["steps"],
            "save_every": TRAIN["save_every"],
            "learning_rate": TRAIN["lr"],
            "action_chunk": 32,
            "tasks": limits,
            "seed": SEED,
            "models": MODELS,
            "teachers": TEACHERS,
            "sha256": hashes,
        }
        target = root / "protocol.json"
        if target.exists() and read(target) != plan:
            raise ValueError("Inputs changed. Use a separate OPD_ROOT.")
        write(target, plan)
        launch(
            root,
            devices,
            [
                ("prepare", t)
                for t in tasks
                if not (root / "done" / f"prepare_{t}.json").exists()
            ],
        )
        for t in tasks:
            cases(root, t)
        if not (root / "done/smoke_check.json").exists():
            launch(root, devices, [("smoke", "check")])
        launch(
            root,
            devices,
            [
                ("train", a)
                for a in TEACHERS
                if not (root / "done" / f"train_{a}.json").exists()
            ],
        )
        for m in MODELS:
            if not (checkpoint(root, m) / WEIGHTS).is_file():
                raise FileNotFoundError(m)
        launch(
            root,
            devices,
            [
                ("eval", m)
                for m in MODELS
                if not all(
                    (root / "easy" / m / f"{t}.json").exists()
                    and read(root / "easy" / m / f"{t}.json").keys()
                    == cases(root, t).keys()
                    for t in tasks
                )
            ],
        )
        summarize(root, tasks)


if __name__ == "__main__":
    main()
