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

"""Export only verified OPD metrics and publish to a dedicated GitHub branch."""

import csv
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from examples.embodiment.robotwin_opd.run import (
    MODELS,
    STEPS,
    TEACHERS,
    cases,
    read,
    summarize,
    write,
)

REMOTE = "git@github.com:108bpm/RLinf_OPD_RoboTwin.git"


def export(root: Path, out: Path) -> None:
    """Recheck all evaluation and training rows before exporting allowlisted files."""
    plan = read(root / "protocol.json")
    tasks = sorted(plan["tasks"])
    summarize(root, tasks)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "protocol.json", plan)
    shutil.copyfile(root / "analysis.md", out / "README.md")
    shutil.copyfile(root / "scores.csv", out / "scores.csv")
    with (out / "training.csv").open("w") as f:
        writer = csv.writer(f)
        keys = ["loss", "adv_mean", "adv_abs", "grad_norm"]
        writer.writerow(["arm", "step", *keys])
        for arm in TEACHERS:
            for step in range(1, STEPS[-1] + 1):
                row = read(root / arm / f"step_{step}.json")
                if not all(math.isfinite(row[k]) for k in keys):
                    raise ValueError("Invalid training metrics")
                writer.writerow([arm, step, *(row[k] for k in keys)])
    with (out / "episodes.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "task", "seed", "success"])
        for task in tasks:
            write(out / "cases" / f"{task}.json", cases(root, task))
            for model in MODELS:
                for seed, ok in sorted(
                    read(root / "easy" / model / f"{task}.json").items()
                ):
                    writer.writerow([model, task, seed, int(ok)])


def publish(root: Path) -> None:
    """Publish a fresh result directory by fast-forward only."""
    run_id = os.environ["OPD_ID"]
    if not re.fullmatch("[a-zA-Z0-9_-]+", run_id):
        raise ValueError("Invalid OPD_ID")
    branch = f"results/robotwin-opd-{run_id}"
    remote = os.environ.get("OPD_REMOTE", REMOTE)
    if remote not in {REMOTE, "https://github.com/108bpm/RLinf_OPD_RoboTwin.git"}:
        raise ValueError("Unexpected result destination")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "stage"
        export(root, stage)
        for attempt in range(6):
            repo = Path(tmp) / str(attempt)

            def git(*args):
                return subprocess.check_output(
                    ["git", "-C", str(repo), *args], text=True, timeout=600
                ).strip()

            try:
                repo.mkdir()
                git("init", "-q")
                git("remote", "add", "origin", remote)
                exists = git("ls-remote", "origin", f"refs/heads/{branch}")
                git("fetch", "--depth=1", "origin", branch if exists else "main")
                git("checkout", "-q", "-b", branch, "FETCH_HEAD")
                rel = f"experiment_results/robotwin_opd/{run_id}"
                dest = repo / rel
                if exists:
                    from filecmp import dircmp

                    def same(diff):
                        return not (
                            diff.left_only
                            or diff.right_only
                            or diff.diff_files
                            or diff.funny_files
                            or diff.common_funny
                        ) and all(same(sub) for sub in diff.subdirs.values())

                    if not dest.is_dir() or not same(dircmp(stage, dest)):
                        raise ValueError(
                            "Remote results already exist with different contents"
                        )
                else:
                    shutil.copytree(stage, dest)
                    git("add", "-f", "--", rel)
                    git(
                        "commit",
                        "-s",
                        "-m",
                        "docs: publish complete RoboTwin OPD results",
                    )
                    git("push", "origin", f"HEAD:refs/heads/{branch}")
                sha = git("rev-parse", "HEAD")
                if git("ls-remote", "origin", f"refs/heads/{branch}").split()[0] != sha:
                    raise RuntimeError("Unexpected remote commit")
                write(
                    root / "published.json",
                    {
                        "commit": sha,
                        "url": f"https://github.com/108bpm/RLinf_OPD_RoboTwin/tree/{sha}/{rel}",
                    },
                )
                return
            except subprocess.SubprocessError:
                if attempt == 5:
                    raise
                time.sleep(30 * 2**attempt)


if __name__ == "__main__":
    publish(Path(os.environ["OPD_ROOT"]))
