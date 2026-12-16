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


"""Pi0.5 prefix conditioning with one frozen AIM score per observation."""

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
    """Apply the single-value-token specialization of Cosmos prefix steering."""

    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        if not 0 <= dropout <= 1:
            raise ValueError("aim_value_dropout must be in [0, 1]")
        self.dropout = dropout
        self.encoder = nn.Sequential(
            nn.LayerNorm(3),
            nn.Linear(3, 256),
            nn.SiLU(),
            nn.Linear(256, width),
            nn.LayerNorm(width),
        )
        # With only one key, softmax is always one. Fold the attention value
        # and output projections into one linear map shared by all queries.
        self.output = nn.Linear(width, width)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self, prefix: torch.Tensor, padding_mask: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """Add the gated residual to valid tokens, dropping V per SFT example."""
        batch = prefix.shape[0]
        value = torch.as_tensor(value, device=prefix.device, dtype=torch.float32)
        if value.shape not in ((batch,), (batch, 1)):
            raise ValueError("Expected one AIM value per observation")
        value = value.reshape(batch)
        if not ((value >= 0) & (value <= 1)).all():
            raise ValueError("AIM values must be finite and in [0, 1]")
        # Compute logits before casting to bfloat16, including at V=0 or 1.
        value = value.clamp(1e-4, 1 - 1e-4)
        features = torch.stack((value, 1 - value, torch.logit(value)), dim=-1)
        token = self.encoder(features.to(self.gate.dtype))
        residual = self.gate.tanh() * self.output(token)
        keep = padding_mask.bool()
        if self.training and self.dropout:
            keep = keep & (torch.rand(batch, 1, device=prefix.device) >= self.dropout)
        return prefix + residual.to(prefix.dtype)[:, None, :] * keep[..., None]
