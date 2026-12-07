"""Cascade-style 3D CNN confidence model for the multi-round Bell prep.

The 3D analogue of ``online/model.py``: consumes the measured syndrome volume
with shape ``(batch, 2, rounds, d+1, d+1)`` (channel = patch A/B, X and Z
checks combined on the even-coordinate grid, readout layer withheld) and emits
one logit trained against ``mwpm_agree``:

    sigmoid(confidence_logit) = P(MWPM correct | measured syndromes)

Architecture is the 20260529 ``CascadeConfidenceCNN``
(``logical_0_preparation/neural_postselection/model.py``) with the validated
``embed.bias=True`` fix, plus a configurable ``in_channels`` (the logical-zero
model hard-coded 1 channel; the Bell pair needs one channel per patch so the
first conv can form the cross-patch parities that carry the signal).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


def _num_groups(channels: int, preferred: int = 8) -> int:
    groups = min(preferred, channels)
    while channels % groups != 0:
        groups -= 1
    return groups


@dataclass(frozen=True)
class Bell3DModelConfig:
    in_channels: int = 2
    hidden_channels: int = 128
    depth: int = 8
    bottleneck_ratio: int = 4
    kernel_size: int = 3
    dropout: float = 0.0


class PreActBottleneck3D(nn.Module):
    """Pre-activation residual bottleneck block with local 3D convolution."""

    def __init__(
        self,
        channels: int,
        *,
        bottleneck_channels: int,
        kernel_size: int,
        residual_scale: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd so padding preserves shape")
        padding = kernel_size // 2
        groups = _num_groups(channels)

        self.net = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv3d(channels, bottleneck_channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, bottleneck_channels),
            nn.SiLU(),
            nn.Conv3d(
                bottleneck_channels,
                bottleneck_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.GroupNorm(1, bottleneck_channels),
            nn.SiLU(),
            nn.Conv3d(bottleneck_channels, channels, kernel_size=1, bias=False),
            nn.Dropout3d(dropout) if dropout > 0 else nn.Identity(),
        )
        self.residual_scale = residual_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.residual_scale * self.net(x)


class Bell3DConfidenceCNN(nn.Module):
    """Encoder/backbone/pool/head confidence model over the syndrome volume."""

    def __init__(self, config: Bell3DModelConfig) -> None:
        super().__init__()
        if config.in_channels <= 0:
            raise ValueError("in_channels must be positive")
        if config.hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if config.depth <= 0:
            raise ValueError("depth must be positive")
        if config.bottleneck_ratio <= 0:
            raise ValueError("bottleneck_ratio must be positive")

        bottleneck_channels = max(1, config.hidden_channels // config.bottleneck_ratio)
        residual_scale = 1.0 / math.sqrt(2.0 * config.depth)
        self.config = config

        self.embed = nn.Conv3d(
            config.in_channels,
            config.hidden_channels,
            kernel_size=config.kernel_size,
            padding=config.kernel_size // 2,
            bias=True,
        )
        self.backbone = nn.Sequential(
            *[
                PreActBottleneck3D(
                    config.hidden_channels,
                    bottleneck_channels=bottleneck_channels,
                    kernel_size=config.kernel_size,
                    residual_scale=residual_scale,
                    dropout=config.dropout,
                )
                for _ in range(config.depth)
            ],
        )
        self.norm = nn.GroupNorm(
            _num_groups(config.hidden_channels), config.hidden_channels
        )
        self.activation = nn.SiLU()
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.confidence_head = nn.Sequential(
            nn.Linear(config.hidden_channels, config.hidden_channels),
            nn.SiLU(),
            nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity(),
            nn.Linear(config.hidden_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 5:
            raise ValueError("expected input shape (batch, channels, time, rows, cols)")
        if x.shape[1] != self.config.in_channels:
            raise ValueError(
                f"expected {self.config.in_channels} input channels, got {x.shape[1]}"
            )
        h = self.embed(x)
        h = self.backbone(h)
        h = self.activation(self.norm(h))
        h = self.pool(h).flatten(1)
        return {"confidence_logit": self.confidence_head(h).squeeze(-1)}


def build_model(config: Bell3DModelConfig) -> Bell3DConfidenceCNN:
    return Bell3DConfidenceCNN(config)
