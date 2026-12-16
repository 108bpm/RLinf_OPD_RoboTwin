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


"""Pi0.5 prefix conditioning with frozen AIM spatial value latents per observation."""

import torch
from torch import nn


def convert_starvla_pi05(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Map StarVLA's Pi0.5 base to the native OpenPI module hierarchy."""
    converted = {}
    for name, value in weights.items():
        if name.startswith("vlm.model."):
            name = "paligemma_with_expert.paligemma." + name.removeprefix("vlm.model.")
        elif name.startswith("action_head.gemma_expert."):
            name = "paligemma_with_expert." + name.removeprefix("action_head.")
        elif name.startswith("action_head."):
            name = name.removeprefix("action_head.")
        else:
            raise ValueError(f"Unknown StarVLA parameter {name}")
        converted[name] = value
    return converted


class AimValueAdapter(nn.Module):
    """Attend to position-aware patches of the future AIM mask latent."""

    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        if not 0 <= dropout <= 1:
            raise ValueError("aim_value_dropout must be in [0, 1]")
        self.dropout = dropout
        # Nonoverlapping patches align with both wrist and head boundaries.
        self.encoder = nn.Sequential(
            nn.Linear(48 * 4, 256), nn.SiLU(), nn.LayerNorm(256)
        )
        self.position = nn.Parameter(torch.randn(1, 120, 256) * 0.02)
        self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256))
        self.kv = nn.Linear(256, 512)
        self.output = nn.Linear(256, width, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self, prefix: torch.Tensor, padding_mask: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """Fuse the packed camera grid with valid prefix tokens."""
        batch = prefix.shape[0]
        value = torch.as_tensor(value, device=prefix.device, dtype=self.gate.dtype)
        if value.shape != (batch, 48, 1, 24, 20) or not torch.isfinite(value).all():
            raise ValueError("Expected finite AIM mask latents [B,48,1,24,20]")
        patches = value.reshape(batch, 48, 1, 12, 2, 10, 2).permute(0, 2, 3, 5, 1, 4, 6)
        tokens = self.encoder(patches.reshape(batch, 120, 192)) + self.position
        q = self.query(prefix.to(self.gate.dtype))
        k, v = self.kv(tokens).chunk(2, dim=-1)
        heads = [x.reshape(batch, -1, 4, 64).transpose(1, 2) for x in (q, k, v)]
        context = nn.functional.scaled_dot_product_attention(*heads)
        residual = self.gate.tanh() * self.output(
            context.transpose(1, 2).reshape(batch, -1, 256)
        )
        keep = padding_mask.bool()
        if self.training and self.dropout:
            keep = keep & (torch.rand(batch, 1, device=prefix.device) >= self.dropout)
        return prefix + residual.to(prefix.dtype) * keep[..., None]
