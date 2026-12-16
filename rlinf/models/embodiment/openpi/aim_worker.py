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

"""Run frozen AIM in its own Python environment for RoboTwin V inference."""

import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def pool_value(decoded: torch.Tensor) -> torch.Tensor:
    """Average the top 1% intensity over future frames for each camera."""
    maps = ((decoded[:, :, 1:].float().mean(dim=1) + 1) / 2).clamp(0, 1)
    height, width = maps.shape[-2:]
    views = (
        maps[..., : height // 3, : width // 2],
        maps[..., : height // 3, width // 2 :],
        maps[..., height // 3 :, :],
    )
    scores = []
    for view in views:
        pixels = view.flatten(start_dim=-2)
        top = pixels.topk(math.ceil(pixels.shape[-1] / 100)).values
        scores.append(top.mean(dim=(-1, -2)))
    return torch.stack(scores).mean(dim=0)


class AimPrior:
    """Predict spatial intensity from the current head and two wrist views."""

    def __init__(self, steps: int) -> None:
        from wan_va.configs import VA_CONFIGS
        from wan_va.modules import (
            load_text_encoder,
            load_tokenizer,
            load_transformer,
            load_vae,
        )
        from wan_va.utils import FlowMatchScheduler

        if steps < 1 or torch.cuda.device_count() != 1:
            raise ValueError("Expected positive AIM steps and one assigned GPU")
        self.cfg = VA_CONFIGS["robotwin_mask_joint"]
        self.steps = steps
        self.dtype = torch.bfloat16
        self.device = torch.device("cuda:0")
        assets = Path(os.environ["WAN22_PRETRAINED_MODEL_PATH"])

        self.tokenizer = load_tokenizer(str(assets / "tokenizer"))
        self.encoder = load_text_encoder(
            str(assets / "text_encoder"), self.dtype, self.device
        ).eval()
        self.vae = load_vae(str(assets / "vae"), self.dtype, self.device).eval()
        self.model = load_transformer(
            str(Path(os.environ["AIM_CHECKPOINT"]) / "transformer"),
            self.dtype,
            self.device,
            attn_mode="torch",
        ).eval()
        if not torch.count_nonzero(self.model.mask_proj_out.weight).item():
            raise RuntimeError("AIM mask projection has no trained weights")
        self.mean = torch.tensor(
            self.vae.config.latents_mean, device=self.device, dtype=self.dtype
        )[None, :, None, None, None]
        self.std = torch.tensor(
            self.vae.config.latents_std, device=self.device, dtype=self.dtype
        )[None, :, None, None, None]
        self.scheduler = FlowMatchScheduler(
            shift=self.cfg.snr_shift, sigma_min=0.0, extra_one_step=True
        )

    @lru_cache(maxsize=64)
    def encode_task(self, task: str) -> torch.Tensor:
        """Cache instruction embeddings on CPU."""
        inputs = self.tokenizer(
            task,
            padding="max_length",
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)
        hidden = self.encoder(**inputs).last_hidden_state
        return hidden.masked_fill(~inputs.attention_mask[..., None].bool(), 0).cpu()

    def encode_view(self, image: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
        """Encode the current RGB observation using Wan's causal VAE."""
        rgb = torch.as_tensor(image, device=self.device).permute(0, 3, 1, 2)
        video = F.interpolate(
            rgb.float(), size=size, mode="bilinear", align_corners=False
        )
        video = (video / 127.5 - 1).to(self.dtype).unsqueeze(2)
        latent = self.vae.encode(video).latent_dist.mode()
        return (latent - self.mean) / self.std

    @torch.inference_mode()
    def predict(self, images: dict, tasks: list[str]) -> list[float]:
        """Run independent joint video/mask predictions and return only V."""
        head = self.encode_view(images["primary"], (self.cfg.height, self.cfg.width))
        wrist_size = (self.cfg.height // 2, self.cfg.width // 2)
        left = self.encode_view(images["wrist"], wrist_size)
        right = self.encode_view(images["right_wrist"], wrist_size)
        conditioned = torch.cat((torch.cat((left, right), dim=-1), head), dim=-2)
        text = torch.cat([self.encode_task(task) for task in tasks]).to(self.device)
        mask = self._denoise(conditioned, text, images["seed"])
        decoded = self.vae.decode(mask * self.std + self.mean).sample
        return pool_value(decoded).tolist()

    def _denoise(
        self, conditioned: torch.Tensor, text: torch.Tensor, seeds: np.ndarray
    ) -> torch.Tensor:
        """Denoise video and mask in separate passes without episode history."""
        from wan_va.utils import data_seq_to_patch, get_mesh_id

        batch, channels, _, height, width = conditioned.shape
        frames = self.cfg.frame_chunk_size
        patch = self.cfg.patch_size
        noise_shape = (1, channels, frames, height, width)
        generators = [
            torch.Generator(device=self.device).manual_seed(int(seed)) for seed in seeds
        ]
        video, mask = (
            torch.cat(
                [
                    torch.randn(
                        noise_shape, device=self.device, dtype=self.dtype, generator=g
                    )
                    for g in generators
                ],
                dim=0,
            )
            for _ in range(2)
        )
        grid = get_mesh_id(frames // patch[0], height // patch[1], width // patch[2], 0)
        grid = grid.to(self.device)[None].expand(2 * batch, -1, -1)
        positive = text.expand(batch, -1, -1)
        text_cfg = torch.cat((positive, torch.zeros_like(positive)))
        timesteps = torch.empty((2 * batch, frames), device=self.device)
        self.scheduler.set_timesteps(self.steps)
        for timestep in self.scheduler.timesteps:
            timesteps.fill_(float(timestep))
            timesteps[:, 0] = 0
            video[:, :, :1] = conditioned
            inputs = {
                "noisy_latents": video.repeat(2, 1, 1, 1, 1),
                "timesteps": timesteps,
                "grid_id": grid,
                "text_emb": text_cfg,
            }
            video_prediction = self.model(inputs)
            inputs["noisy_mask_latents"] = mask.repeat(2, 1, 1, 1, 1)
            _, mask_prediction = self.model(inputs)
            updated = []
            for latents, prediction in (
                (video, video_prediction),
                (mask, mask_prediction),
            ):
                positive, negative = data_seq_to_patch(
                    patch, prediction, frames, height, width, batch_size=2 * batch
                ).chunk(2)
                guided = negative + self.cfg.guidance_scale * (positive - negative)
                updated.append(self.scheduler.step(guided, timestep, latents))
            video, mask = updated
        return mask


def main() -> None:
    """Process one NPZ request per line, keeping the model resident."""
    # Reserve stdout for one response per request, including when third-party
    # model loaders write diagnostics to the process file descriptor.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w") as responses:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        model = AimPrior(int(os.environ.get("AIM_STEPS", "25")))
        for line in sys.stdin:
            request = json.loads(line)
            with np.load(request["input"], allow_pickle=False) as images:
                scores = model.predict(images, request["tasks"])
            print(json.dumps(scores, allow_nan=False), file=responses, flush=True)


if __name__ == "__main__":
    main()
