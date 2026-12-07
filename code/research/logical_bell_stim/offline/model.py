"""2D ResNet for the offline logical-Bell four-class decoder.

The offline Bell record embeds into a 2D image with local channels
``(C, W, W)``: the rotated-code coordinate grid ``(y, x)`` is the spatial plane.
The raw on-disk record has ``layer x basis x patch = 8`` channels (see
``layout.py``), which the dataloader reduces to the model input (see
``data._materialize_batch``). Two representations are supported and selected by
the dataloader's ``input_repr``; the model just takes whatever ``in_channels``
they produce:
  * ``bell4`` -> ``in_channels=4`` on the ``(2d+1)`` grid (joint X/Z parities +
    native-basis readouts, one per channel);
  * ``even2`` -> ``in_channels=2`` on the compact ``(d+1)`` even grid (X and Z
    combined at their natural positions; channels are the measured / readout
    layers).
This model is a pre-activation residual 2D CNN (GroupNorm -> SiLU -> Conv2d
bottlenecks) with global average pooling and a configurable MLP head emitting
``num_classes`` logits:

    forward(x) -> {"class_logits": (batch, num_classes)}

It is trained with cross-entropy against the four-class label
``label = 2*ell_z + ell_x``; ``softmax(class_logits)`` is the posterior over the
logical-discrepancy classes and ``argmax`` is the decode. ``AdaptiveAvgPool2d``
makes the class size-agnostic, so one config handles every distance. The head
defaults to the original single-hidden-layer MLP (byte-compatible with old
checkpoints); ``head_hidden_layers`` / ``head_hidden_channels`` / ``head_norm``
build a deeper, wider, LayerNorm'd head for a stronger logit map.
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
    in_channels: int = 4  # 4-channel Bell input (data._materialize_batch reduces the 8-ch on-disk record)
    num_classes: int = 4
    hidden_channels: int = 128
    depth: int = 8
    bottleneck_ratio: int = 4
    kernel_size: int = 3
    dropout: float = 0.0
    # Classifier head after global average pooling. Defaults reproduce the
    # original single-hidden-layer MLP head byte-for-byte (so old checkpoints
    # still load). Increase head_hidden_layers / set head_norm / widen
    # head_hidden_channels for a stronger logit map.
    head_hidden_layers: int = 1     # number of Linear+SiLU hidden blocks before the logits
    head_hidden_channels: int = 0   # 0 -> use hidden_channels
    head_norm: bool = False         # add LayerNorm in each head hidden block


class PreActBottleneck2D(nn.Module):
    """Pre-activation residual bottleneck block with local 2D convolution."""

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
            nn.Conv2d(channels, bottleneck_channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, bottleneck_channels),
            nn.SiLU(),
            nn.Conv2d(
                bottleneck_channels,
                bottleneck_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.GroupNorm(1, bottleneck_channels),
            nn.SiLU(),
            nn.Conv2d(bottleneck_channels, channels, kernel_size=1, bias=False),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
        )
        self.residual_scale = residual_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.residual_scale * self.net(x)


class BellResNet2D(nn.Module):
    """Pre-activation 2D ResNet emitting four-class logits."""

    def __init__(
        self,
        *,
        in_channels: int = 4,
        num_classes: int = 4,
        hidden_channels: int = 128,
        depth: int = 8,
        bottleneck_ratio: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.0,
        head_hidden_layers: int = 1,
        head_hidden_channels: int = 0,
        head_norm: bool = False,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError("in_channels must be positive")
        if num_classes <= 1:
            raise ValueError("num_classes must be >= 2")
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if depth <= 0:
            raise ValueError("depth must be positive")
        if bottleneck_ratio <= 0:
            raise ValueError("bottleneck_ratio must be positive")
        if head_hidden_layers < 1:
            raise ValueError("head_hidden_layers must be >= 1")

        bottleneck_channels = max(1, hidden_channels // bottleneck_ratio)
        residual_scale = 1.0 / math.sqrt(2.0 * depth)

        self.config = ModelConfig(
            in_channels=in_channels,
            num_classes=num_classes,
            hidden_channels=hidden_channels,
            depth=depth,
            bottleneck_ratio=bottleneck_ratio,
            kernel_size=kernel_size,
            dropout=dropout,
            head_hidden_layers=head_hidden_layers,
            head_hidden_channels=head_hidden_channels,
            head_norm=head_norm,
        )
        self.in_channels = in_channels
        self.embed = nn.Conv2d(
            in_channels,
            hidden_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=True,
        )
        self.backbone = nn.Sequential(
            *[
                PreActBottleneck2D(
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
        self.pool = nn.AdaptiveAvgPool2d(1)
        head_hidden = head_hidden_channels or hidden_channels
        is_legacy_head = (
            head_hidden_layers == 1 and not head_norm and head_hidden == hidden_channels
        )
        if is_legacy_head:
            # Byte-identical to the original head so pre-existing checkpoints load.
            self.head = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.SiLU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                nn.Linear(hidden_channels, num_classes),
            )
        else:
            # Stronger configurable MLP head: head_hidden_layers x (Linear[+LayerNorm]
            # +SiLU[+Dropout]) then the linear logit projection.
            layers: list[nn.Module] = []
            in_features = hidden_channels
            for _ in range(head_hidden_layers):
                layers.append(nn.Linear(in_features, head_hidden))
                if head_norm:
                    layers.append(nn.LayerNorm(head_hidden))
                layers.append(nn.SiLU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
                in_features = head_hidden
            layers.append(nn.Linear(in_features, num_classes))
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
        return {"class_logits": self.head(h)}


def build_model(config: ModelConfig) -> BellResNet2D:
    return BellResNet2D(
        in_channels=config.in_channels,
        num_classes=config.num_classes,
        hidden_channels=config.hidden_channels,
        depth=config.depth,
        bottleneck_ratio=config.bottleneck_ratio,
        kernel_size=config.kernel_size,
        dropout=config.dropout,
        head_hidden_layers=config.head_hidden_layers,
        head_hidden_channels=config.head_hidden_channels,
        head_norm=config.head_norm,
    )


__all__ = ["ModelConfig", "BellResNet2D", "build_model"]
