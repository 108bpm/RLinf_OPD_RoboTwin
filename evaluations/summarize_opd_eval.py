#!/usr/bin/env python3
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

"""Build CSV and JSON summaries for an OPD checkpoint evaluation sweep."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

PREFERRED_LABEL_ORDER = {
    "baseline": 0,
    "teacher": 1,
    **{f"global_step_{step}": step + 2 for step in range(10, 10000, 10)},
}


def _read_config(target_dir: Path) -> dict[str, Any]:
    config_path = target_dir / "tensorboard" / "config.yaml"
    if not config_path.is_file():
        return {}
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    return config if isinstance(config, dict) else {}


def _read_scalars(target_dir: Path) -> dict[str, float]:
    event_dir = target_dir / "tensorboard"
    if not any(event_dir.glob("events.out.tfevents.*")):
        return {}
    accumulator = EventAccumulator(str(event_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    metrics = {}
    for tag in accumulator.Tags().get("scalars", []):
        events = accumulator.Scalars(tag)
        if events:
            metrics[tag] = float(events[-1].value)
    return metrics


def _target_sort_key(target_dir: Path) -> tuple[int, str]:
    return (PREFERRED_LABEL_ORDER.get(target_dir.name, 100000), target_dir.name)


def collect_rows(sweep_dir: Path) -> list[dict[str, Any]]:
    """Collect one row per target directory in a sweep."""
    rows = []
    target_dirs = sorted(
        (path for path in sweep_dir.iterdir() if path.is_dir()),
        key=_target_sort_key,
    )
    for target_dir in target_dirs:
        config = _read_config(target_dir)
        metrics = _read_scalars(target_dir)
        runner = config.get("runner", {})
        rollout = config.get("rollout", {})
        model = rollout.get("model", {})
        if (target_dir / "COMPLETED").exists():
            status = "completed"
        elif (target_dir / "FAILED").exists():
            status = "failed"
        elif config:
            status = "running"
        else:
            continue
        row = {
            "label": target_dir.name,
            "status": status,
            "model_path": model.get("model_path", ""),
            "checkpoint_path": runner.get("ckpt_path") or "",
            **metrics,
        }
        rows.append(row)
    return rows


def write_summaries(sweep_dir: Path, rows: list[dict[str, Any]]) -> None:
    """Write stable machine-readable and spreadsheet-friendly summaries."""
    json_path = sweep_dir / "summary.json"
    with json_path.open("w", encoding="utf-8") as json_file:
        json.dump(rows, json_file, indent=2, ensure_ascii=False)
        json_file.write("\n")

    preferred_columns = [
        "label",
        "status",
        "eval/success_once",
        "eval/num_trajectories",
        "eval/episode_len",
        "eval/return",
        "model_path",
        "checkpoint_path",
    ]
    discovered_columns = sorted({key for row in rows for key in row})
    columns = preferred_columns + [
        column for column in discovered_columns if column not in preferred_columns
    ]
    csv_path = sweep_dir / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args()
    if not args.sweep_dir.is_dir():
        raise SystemExit(f"Sweep directory does not exist: {args.sweep_dir}")
    rows = collect_rows(args.sweep_dir)
    write_summaries(args.sweep_dir, rows)
    completed = sum(row["status"] == "completed" for row in rows)
    print(f"Updated {args.sweep_dir}/summary.csv ({completed}/{len(rows)} complete)")


if __name__ == "__main__":
    main()
