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


"""Resume the RoboTwin easy comparison, prioritizing all baseline evaluations."""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
STEPS = tuple(range(3000, 30001, 3000))


def protocol(robotwin: Path) -> dict:
    """Use the project's task limits and identical reset seeds in all three arms."""
    limits = yaml.safe_load((robotwin / "task_config/_eval_step_limit.yml").read_text())
    if len(limits) != 50:
        raise ValueError("Expected all 50 tasks")
    seeds = [101 + 100 * i for i in range(50)]
    return {
        "setting": "demo_clean",
        "tasks": {
            name: {"limit": limit, "seeds": seeds} for name, limit in limits.items()
        },
    }


def completed(checkpoint: Path) -> bool:
    """Require policy, optimizer, loader and RNG snapshots before resuming."""
    actor = checkpoint / "actor"
    return all(
        (actor / file).is_file()
        for file in ("dcp_checkpoint/.metadata", "data.pt", "rng.pt")
    ) and zipfile.is_zipfile(actor / "model_state_dict/full_weights.pt")


def run(args: list[str], gpu: str | None = None) -> None:
    """Propagate worker failures to the queue supervisor."""
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    print("Launching", args, "GPU", gpu, flush=True)
    subprocess.run([sys.executable, "-u", *args], cwd=REPO, env=env, check=True)


def partition(args: list[str], devices: list[str]) -> None:
    """Shard by task or by training episode, with one process per visible GPU."""
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs = [
            pool.submit(
                run,
                [*args, "--rank", str(rank), "--world-size", str(len(devices))],
                gpu,
            )
            for rank, gpu in enumerate(devices)
        ]
        for job in jobs:
            job.result()


def train(root: Path, use_v: bool, micro: int) -> Path:
    """Resume the latest contiguous complete checkpoint from the requested arm."""
    name = "pi05_aim_v" if use_v else "pi05_baseline"
    directory = root / name / "checkpoints"
    args = [
        "examples/sft/train_vla_sft.py",
        "--config-name",
        "robotwin_pi05_sft",
        f"runner.logger.log_path={root}",
        f"runner.logger.experiment_name={name}",
        f"actor.micro_batch_size={micro}",
    ]
    if use_v:
        args.extend(
            [
                "actor.model.openpi.aim_value_mode=train",
                f"data.aim_cache={root / 'cache'}",
            ]
        )
    ready = [step for step in STEPS if completed(directory / f"global_step_{step}")]
    if ready != list(STEPS[: len(ready)]):
        raise RuntimeError(f"Missing intermediate checkpoint in {directory}")
    if len(ready) < len(STEPS):
        if ready:
            args.append(f"runner.resume_dir={directory}/global_step_{ready[-1]}")
        run(args)
    if not all(completed(directory / f"global_step_{step}") for step in STEPS):
        raise RuntimeError(f"Incomplete checkpoints in {directory}")
    return directory


def rates(directory: Path, tasks: dict) -> dict[str, float] | None:
    """Return per-task success rates once all paired seeds have outcomes."""
    scores = {}
    for task, spec in tasks.items():
        path = directory / f"{task}.json"
        if not path.exists():
            return None
        results = json.loads(path.read_text())
        required = {str(seed) for seed in spec["seeds"]}
        if set(results) - required or not all(
            isinstance(v, bool) for v in results.values()
        ):
            raise ValueError(f"Invalid outcomes in {path}")
        if set(results) != required:
            return None
        scores[task] = sum(results.values()) / len(required)
    return scores


def sweep(
    root: Path, checkpoints: Path, mode: str, devices: list[str], tasks: dict
) -> None:
    """Resume unfinished task files and publish one CSV row per checkpoint."""
    rows = []
    for step in STEPS:
        target = root / "easy" / mode / f"global_step_{step}"
        scores = rates(target, tasks)
        if scores is None:
            partition(
                [
                    "evaluations/robotwin/eval_pi05_easy.py",
                    "--checkpoint",
                    str(checkpoints / f"global_step_{step}"),
                    "--mode",
                    mode,
                    "--output",
                    str(target),
                    "--protocol",
                    str(root / "protocol.json"),
                ],
                devices,
            )
            scores = rates(target, tasks)
        if scores is None:
            raise RuntimeError(f"Missing results in {target}")
        rows.append(
            {"step": step, "mean_success": sum(scores.values()) / len(scores), **scores}
        )
        summary = root / "easy" / f"{mode}.csv"
        with summary.with_suffix(".tmp").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary.with_suffix(".tmp").replace(summary)


def main() -> None:
    """Run the fixed comparison on a single allocation of one or more GPUs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--cache-batch", type=int, default=2)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ["RUN_ROOT"]).resolve()
    robotwin = Path(os.environ["ROBOTWIN_PATH"]).resolve()
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if (
        not all(devices)
        or len(set(devices)) != len(devices)
        or args.micro_batch < 1
        or 128 % (len(devices) * args.micro_batch)
        or args.cache_batch < 1
    ):
        parser.error(
            "Set distinct visible GPUs and a micro-batch such that GPU count × micro-batch divides 128"
        )
    root.mkdir(parents=True, exist_ok=True)
    inputs = root / "inputs"
    os.environ.update(
        REPO_PATH=str(REPO),
        EMBODIED_PATH=str(REPO / "examples/sft"),
        ROBOTWIN_SFT_INPUTS=str(inputs),
        ROBOTWIN_PATH=str(robotwin),
        ASSETS_PATH=str(robotwin),
        PYTHONPATH=os.pathsep.join(
            [str(REPO), str(robotwin), os.environ.get("PYTHONPATH", "")]
        ),
    )
    with (root / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = protocol(robotwin)
        manifest = root / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != spec:
            raise ValueError("The existing easy protocol differs; use a fresh RUN_ROOT")
        if not manifest.exists():
            stage = manifest.with_suffix(".tmp")
            stage.write_text(json.dumps(spec, indent=2))
            stage.replace(manifest)
        if not (inputs / "manifest.json").is_file():
            run(
                [
                    "examples/sft/prepare_robotwin_aim_v.py",
                    os.environ["ROBOTWIN_DATA"],
                    str(inputs),
                ]
            )
        selection = json.loads((inputs / "selection.json").read_text())
        expected = {(task, i) for task in spec["tasks"] for i in range(50)}
        if {
            (s["task"], s["episode"]) for s in selection.values()
        } != expected or json.loads((inputs / "manifest.json").read_text()) != list(
            range(2500)
        ):
            raise ValueError("Expected exactly 50 expert trajectories per task")
        baseline = train(root, False, args.micro_batch)
        sweep(root, baseline, "baseline", devices, spec["tasks"])
        if args.baseline_only:
            return
        root = root / "aim_latent_v1"
        root.mkdir(exist_ok=True)
        stage = root / "protocol.tmp"
        stage.write_bytes(manifest.read_bytes())
        stage.replace(root / "protocol.json")
        partition(
            [
                "examples/sft/cache_robotwin_aim_v.py",
                str(inputs),
                str(root / "cache"),
                "--batch-size",
                str(args.cache_batch),
            ],
            devices,
        )
        conditioned = train(root, True, args.micro_batch)
        for mode in ("online", "masked"):
            sweep(root, conditioned, mode, devices, spec["tasks"])


if __name__ == "__main__":
    main()
