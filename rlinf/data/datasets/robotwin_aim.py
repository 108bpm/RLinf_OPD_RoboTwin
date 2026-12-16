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


"""RoboTwin Pi0.5 SFT with aligned, cached AIM mask latents."""

import dataclasses
import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
from torch.utils.data import DistributedSampler, default_collate
from torchdata.stateful_dataloader import StatefulDataLoader

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def decode_camera(frame: np.ndarray | bytes) -> np.ndarray:
    """Undo RoboTwin's OpenCV JPEG encoding of the simulator RGB array."""
    if isinstance(frame, bytes):
        with Image.open(io.BytesIO(frame)) as image:
            return np.asarray(image.convert("RGB"))[..., ::-1].copy()
    return frame


CACHE_DTYPE = np.dtype(
    [("episode", "<i8"), ("frame", "<i8"), ("latent", "<f2", (48, 1, 24, 20))]
)


def read_values(
    path: Path, episode: int, frames: np.ndarray, *, validate: bool = True
) -> np.ndarray:
    """Check frame identity without retaining the whole corpus in RAM."""
    cache = np.load(path, mmap_mode="r", allow_pickle=False)
    if cache.dtype != CACHE_DTYPE or cache.shape != frames.shape:
        raise ValueError(f"Invalid AIM latent cache in {path}")
    if not (cache["episode"] == episode).all() or not np.array_equal(
        cache["frame"], frames
    ):
        raise ValueError(f"AIM episode/frame mismatch in {path}")
    if validate and not np.isfinite(cache["latent"]).all():
        raise ValueError(f"Nonfinite AIM latents in {path}")
    return cache["latent"]


class RoboTwinAimDataset:
    """Pair each observation and action chunk with V at its first frame."""

    def __init__(
        self, inputs: Path, cache: Path | None, horizon: int, transform: Callable
    ) -> None:
        self.inputs = inputs
        self.transform = transform
        self.samples = []
        episodes = json.loads((inputs / "manifest.json").read_text())
        if not episodes or len(set(episodes)) != len(episodes):
            raise ValueError("Expected a nonempty list of unique episode indices")
        for episode in episodes:
            name = f"{episode:05d}.npz"
            with np.load(inputs / name, allow_pickle=False) as data:
                frames = data["frame_index"]
                if (
                    frames.ndim != 1
                    or not len(frames)
                    or (np.diff(frames) <= 0).any()
                    or data["actions"].shape != (len(frames), horizon, 14)
                    or data["state"].shape != (len(frames), 14)
                ):
                    raise ValueError(
                        f"Invalid RoboTwin frames or action horizon in {name}"
                    )
            if cache is not None:
                read_values(
                    cache / f"{episode:05d}.npy", episode, frames, validate=False
                )
            self.samples.extend((name, i, episode) for i in range(len(frames)))
        self.cache = cache

    @lru_cache(maxsize=16)
    def _latents(self, episode: int) -> np.ndarray:
        return np.load(
            self.cache / f"{episode:05d}.npy", mmap_mode="r", allow_pickle=False
        )["latent"]

    def __len__(self) -> int:
        return len(self.samples)

    @lru_cache(maxsize=4)
    def _episode(self, name: str) -> dict:
        with np.load(self.inputs / name, allow_pickle=False) as data:
            return dict(data)

    def __getitem__(self, index: int) -> dict:
        name, i, episode = self.samples[index]
        data = self._episode(name)
        item = self.transform(
            {
                "images": {
                    key: decode_camera(data[key][i]).transpose(2, 0, 1)
                    for key in CAMERAS
                },
                "state": data["state"][i].copy(),
                "actions": data["actions"][i].copy(),
                "prompt": data["prompt"].item(),
            }
        )
        if self.cache is not None:
            item["aim_value"] = self._latents(episode)[i].copy()
        return item


def _collate(samples: list[dict]) -> dict:
    from openpi.models.model import Observation

    batch = default_collate(samples)
    result = {"observation": Observation.from_dict(batch), "actions": batch["actions"]}
    if "aim_value" in batch:
        result["aim_value"] = batch["aim_value"]
    return result


def build_aim_loader(
    cfg: Any, config: Any, rank: int, world_size: int
) -> tuple[StatefulDataLoader, Any]:
    """Use the original ALOHA transforms while keeping V out of normalization."""
    from openpi import transforms

    horizon = cfg.actor.model.openpi.action_horizon
    model = dataclasses.replace(config.model, action_horizon=horizon)
    data = config.data.create(config.assets_dirs, model)
    if data.norm_stats is None:
        raise ValueError("Missing RoboTwin norm_stats.json")
    transform = transforms.compose(
        [
            *data.data_transforms.inputs,
            transforms.Normalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
            *data.model_transforms.inputs,
        ]
    )
    mode = cfg.actor.model.openpi.aim_value_mode
    if mode not in ("off", "train") or (mode == "train") != bool(cfg.data.aim_cache):
        raise ValueError("Set an AIM cache exactly when training with V")
    cache = Path(cfg.data.aim_cache) if cfg.data.aim_cache else None
    dataset = RoboTwinAimDataset(
        Path(cfg.data.train_data_paths), cache, horizon, transform
    )
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, seed=cfg.actor.seed, drop_last=True
    )
    loader = StatefulDataLoader(
        dataset,
        sampler=sampler,
        batch_size=cfg.actor.micro_batch_size,
        num_workers=cfg.data.num_workers,
        collate_fn=_collate,
        drop_last=True,
        multiprocessing_context="spawn" if cfg.data.num_workers else None,
    )
    if not len(loader):
        raise ValueError("Not enough AIM examples for one distributed micro-batch")
    return loader, data
