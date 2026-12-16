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


"""Prepare the 50 ALOHA clean demonstrations per official RoboTwin 2.0 task."""

import argparse
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

import h5py
import numpy as np
import yaml
from openpi import transforms
from openpi.shared import normalize

from rlinf.data.datasets.robotwin_aim import CAMERAS
from rlinf.models.embodiment.openpi.policies.aloha_policy import (
    _decode_state,
    _encode_actions_inv,
)

ARCHIVE = "aloha-agilex_clean_50"
HORIZON = 32


def read_episode(archive: zipfile.ZipFile, index: int) -> dict:
    """Pair observation t with the next 32 joint targets, repeating the final pose."""
    prefix = f"{ARCHIVE}/data/episode{index}.hdf5"
    prompt = json.loads(archive.read(f"{ARCHIVE}/instructions/episode{index}.json"))[
        "seen"
    ][0]
    if not prompt.strip():
        raise ValueError(f"Missing instruction in {prefix}")
    with h5py.File(io.BytesIO(archive.read(prefix)), "r") as episode:
        poses = np.asarray(episode["joint_action/vector"], dtype=np.float32)
        if (
            poses.ndim != 2
            or poses.shape[1] != 14
            or len(poses) < 2
            or not np.isfinite(poses).all()
        ):
            raise ValueError(f"Invalid joint data in {prefix}")
        frames = np.arange(len(poses) - 1)
        targets = np.minimum(
            frames[:, None] + np.arange(1, HORIZON + 1), len(poses) - 1
        )
        sample = {
            "state": poses[:-1],
            "actions": poses[targets],
            "frame_index": frames,
            "prompt": prompt,
        }
        for name, camera in zip(
            CAMERAS, ("head_camera", "left_camera", "right_camera"), strict=True
        ):
            rgb = episode[f"observation/{camera}/rgb"]
            if len(rgb) != len(poses) or rgb.dtype.kind != "S":
                raise ValueError(f"Unexpected {camera} data in {prefix}")
            sample[name] = rgb[:-1]
        return sample


def prepare(dataset: Path, output: Path, tasks: list[str]) -> None:
    """Keep the original JPEG bytes and compute shared ALOHA normalization."""
    state_stats = normalize.RunningStats()
    action_stats = normalize.RunningStats()
    delta = transforms.DeltaActions(([True] * 6 + [False]) * 2)
    selection = {}
    for task in sorted(tasks):
        with zipfile.ZipFile(dataset / task / f"{ARCHIVE}.zip") as archive:
            for index in range(50):
                sample = read_episode(archive, index)
                episode = len(selection)
                selection[episode] = {
                    "task": task,
                    "episode": index,
                    "frames": len(sample["state"]),
                }
                np.savez(output / f"{episode:05d}.npz", **sample)
                states = np.stack(
                    [_decode_state(row, adapt_to_pi=True) for row in sample["state"]]
                )
                actions = _encode_actions_inv(
                    sample["actions"].reshape(-1, 14), adapt_to_pi=True
                )
                normalized = delta(
                    {
                        "state": states,
                        "actions": actions.reshape(sample["actions"].shape),
                    }
                )
                state_stats.update(normalized["state"])
                action_stats.update(normalized["actions"])
    normalize.save(
        output,
        {
            "state": state_stats.get_statistics(),
            "actions": action_stats.get_statistics(),
        },
    )
    (output / "selection.json").write_text(json.dumps(selection, indent=2))
    (output / "manifest.json").write_text(json.dumps(list(selection)))


def main() -> None:
    """Publish the complete training set and its index atomically."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        type=Path,
        help="Directory containing <task>/aloha-agilex_clean_50.zip",
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    config = Path(os.environ["ROBOTWIN_PATH"]) / "task_config/_eval_step_limit.yml"
    tasks = list(yaml.safe_load(config.read_text()))
    if len(tasks) != 50:
        raise ValueError("Expected the official 50-task RoboTwin suite")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        prepare(args.dataset, stage, tasks)
        stage.rename(args.output)


if __name__ == "__main__":
    main()
