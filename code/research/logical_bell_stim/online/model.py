"""2D ResNet for the ONLINE logical-Bell confidence estimator.

Same pre-activation residual backbone as the offline 4-class decoder
(``offline/model.py`` -- the blocks are imported, not copied), but:

* ``in_channels = 1``: the input is the layer-0 **measured** syndrome only, in
  the dense compact even-grid format (= offline ``even2`` channel 0; see
  ``online/data.py``). The readout layer is withheld by construction.
* the head emits a **single logit**:

      forward(x) -> {"confidence_logit": (batch,)}

  trained with BCE against ``offline_agree``, so

      sigmoid(confidence_logit) = P(offline classifier correct | measured syndrome)

  -- a verifier / postselection score, not a logical decode (the net emits no
  class). Threshold it to accept/abort a shot before the final readout exists.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

# Reuse the offline backbone blocks so the two nets stay architecturally in sync.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline.model import PreActBottleneck2D, _num_groups  # noqa: E402


@dataclass(frozen=True)
class OnlineModelConfig:
    in_channels: int = 1  # measured layer only ('even1'; see online/data.py)
    hidden_channels: int = 128
    depth: int = 8
    bottleneck_ratio: int = 4
    kernel_size: int = 3
    dropout: float = 0.0
    # Head mirrors the offline configurable MLP head, but ends in ONE logit.
    head_hidden_layers: int = 1
    head_hidden_channels: int = 0   # 0 -> use hidden_channels
    head_norm: bool = False


class BellOnlineNet(nn.Module):
    """Pre-activation 2D ResNet emitting a single agree-confidence logit."""

    def __init__(self, config: OnlineModelConfig) -> None:
        super().__init__()
        if config.in_channels <= 0:
            raise ValueError("in_channels must be positive")
        if config.hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if config.depth <= 0:
            raise ValueError("depth must be positive")
        if config.bottleneck_ratio <= 0:
            raise ValueError("bottleneck_ratio must be positive")
        if config.head_hidden_layers < 1:
            raise ValueError("head_hidden_layers must be >= 1")

        bottleneck_channels = max(1, config.hidden_channels // config.bottleneck_ratio)
        residual_scale = 1.0 / math.sqrt(2.0 * config.depth)

        self.config = config
        self.in_channels = config.in_channels
        self.embed = nn.Conv2d(
            config.in_channels,
            config.hidden_channels,
            kernel_size=config.kernel_size,
            padding=config.kernel_size // 2,
            bias=True,
        )
        self.backbone = nn.Sequential(
            *[
                PreActBottleneck2D(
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
            _num_groups(config.hidden_channels), config.hidden_channels,
        )
        self.activation = nn.SiLU()
        self.pool = nn.AdaptiveAvgPool2d(1)

        head_hidden = config.head_hidden_channels or config.hidden_channels
        layers: list[nn.Module] = []
        in_features = config.hidden_channels
        for _ in range(config.head_hidden_layers):
            layers.append(nn.Linear(in_features, head_hidden))
            if config.head_norm:
                layers.append(nn.LayerNorm(head_hidden))
            layers.append(nn.SiLU())
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
            in_features = head_hidden
        layers.append(nn.Linear(in_features, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError("expected input shape (batch, channels, H, W)")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"expected {self.in_channels} input channels, got {x.shape[1]}",
            )
        h = self.embed(x)
        h = self.backbone(h)
        h = self.activation(self.norm(h))
        h = self.pool(h).flatten(1)
        return {"confidence_logit": self.head(h).squeeze(-1)}


def build_model(config: OnlineModelConfig) -> BellOnlineNet:
    return BellOnlineNet(config)


__all__ = ["OnlineModelConfig", "BellOnlineNet", "build_model"]
