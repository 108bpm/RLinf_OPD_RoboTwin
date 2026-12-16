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


"""Cache AIM mask latents for prepared RoboTwin episodes using the online provider."""

import argparse
import hashlib
import json
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from rlinf.data.datasets.robotwin_aim import (
    CACHE_DTYPE,
    CAMERAS,
    decode_camera,
    read_values,
)
from rlinf.models.embodiment.openpi.aim_client import AimClient


def cache_episode(
    client: AimClient, inputs: Path, output: Path, episode: int, batch_size: int
) -> None:
    """Publish a complete episode atomically, checking alignment on resume."""
    name = f"{episode:05d}.npz"
    target = output / f"{episode:05d}.npy"
    with np.load(inputs / name, allow_pickle=False) as data:
        frames = data["frame_index"]
        if target.exists():
            read_values(target, episode, frames)
            return
        head, left, right = (data[key] for key in CAMERAS)
        prompt = data["prompt"].item()

    records = np.empty(len(frames), dtype=CACHE_DTYPE)
    records["episode"] = episode
    records["frame"] = frames
    for start in range(0, len(frames), batch_size):
        chunk = slice(start, start + batch_size)
        seeds = [
            int.from_bytes(
                hashlib.blake2s(
                    f"42:{episode}:{frame}".encode(), digest_size=4
                ).digest(),
                "little",
            )
            for frame in frames[chunk]
        ]
        primary, wrist, other_wrist = (
            np.stack([decode_camera(frame) for frame in camera[chunk]])
            for camera in (head, left, right)
        )
        obs = {
            "main_images": primary,
            "wrist_images": np.stack((wrist, other_wrist), axis=1),
            "task_descriptions": [prompt] * len(seeds),
        }
        records["latent"][chunk] = client.predict(obs, np.asarray(seeds)).numpy()

    with tempfile.TemporaryDirectory(dir=output) as tmp:
        partial = Path(tmp) / target.name
        np.save(partial, records, allow_pickle=False)
        read_values(partial, episode, frames)
        partial.replace(target)


def main() -> None:
    """Run cache generation on one visible CUDA device."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.rank < args.world_size:
        parser.error("Invalid cache partition")
    if args.batch_size < 1 or args.inputs.resolve() == args.output.resolve():
        parser.error("Expected positive batch size and a separate cache directory")
    episodes = json.loads((args.inputs / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    with closing(AimClient(torch.device("cuda:0"))) as client:
        for episode in episodes[args.rank :: args.world_size]:
            cache_episode(client, args.inputs, args.output, episode, args.batch_size)


if __name__ == "__main__":
    main()
