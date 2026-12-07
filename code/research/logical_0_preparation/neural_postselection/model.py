"""Cascade-inspired 3D CNN for neural postselection confidence.

The model consumes a noisy detector syndrome with shape
``(batch, 1, time, rows, cols)`` and predicts whether the perfect-final decoder
is correct for that shot.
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
class ModelConfig:
    hidden_channels: int = 128
    depth: int = 8
    bottleneck_ratio: int = 4
    kernel_size: int = 3
    dropout: float = 0.0
    include_gap_head: bool = False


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


class CascadeConfidenceCNN(nn.Module):
    """Small Cascade-style encoder/backbone/readout confidence model."""

    def __init__(
        self,
        *,
        hidden_channels: int = 128,
        depth: int = 8,
        bottleneck_ratio: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.0,
        include_gap_head: bool = False,
    ) -> None:
        super().__init__()
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if depth <= 0:
            raise ValueError("depth must be positive")
        if bottleneck_ratio <= 0:
            raise ValueError("bottleneck_ratio must be positive")

        bottleneck_channels = max(1, hidden_channels // bottleneck_ratio)
        residual_scale = 1.0 / math.sqrt(2.0 * depth)

        self.config = ModelConfig(
            hidden_channels=hidden_channels,
            depth=depth,
            bottleneck_ratio=bottleneck_ratio,
            kernel_size=kernel_size,
            dropout=dropout,
            include_gap_head=include_gap_head,
        )
        self.embed = nn.Conv3d(
            1,
            hidden_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=True,
        )
        self.backbone = nn.Sequential(
            *[
                PreActBottleneck3D(
                    hidden_channels,
                    bottleneck_channels=bottleneck_channels,
                    kernel_size=kernel_size,
                    residual_scale=residual_scale,
                    dropout=dropout,
                )
                for _ in range(depth)
            ],
        )
        self.norm = nn.GroupNorm(_num_groups(hidden_channels), hidden_channels)
        self.activation = nn.SiLU()
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_channels, 1),
        )
        self.gap_head = (
            nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.SiLU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(hidden_channels, 1),
            )
            if include_gap_head
            else None
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 5:
            raise ValueError("expected input shape (batch, channels, time, rows, cols)")
        if x.shape[1] != 1:
            raise ValueError("expected exactly one input channel")

        h = self.embed(x)
        h = self.backbone(h)
        h = self.activation(self.norm(h))
        h = self.pool(h).flatten(1)
        out = {"confidence_logit": self.confidence_head(h).squeeze(-1)}
        if self.gap_head is not None:
            out["gap_pred"] = self.gap_head(h).squeeze(-1)
        return out


def build_model(config: ModelConfig) -> CascadeConfidenceCNN:
    return CascadeConfidenceCNN(
        hidden_channels=config.hidden_channels,
        depth=config.depth,
        bottleneck_ratio=config.bottleneck_ratio,
        kernel_size=config.kernel_size,
        dropout=config.dropout,
        include_gap_head=config.include_gap_head,
    )
