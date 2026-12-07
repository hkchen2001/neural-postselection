"""3D CNN + one lightweight temporal-attention block, for a DEM with missing
temporal-boundary syndromes.

Input is the detector volume with the FIRST and LAST syndrome layers removed
(`--drop-initial-layer --drop-final-layer`), so the tensor reaching the model is

    x : (B, 1, T, H, W),   T = R + 1 - 2 = d - 1,   H x W = (d-1) x d

    d=5 -> (B,1,4,4,5)      d=7 -> (B,1,6,6,7)      d=9 -> (B,1,8,8,9)

Pipeline
--------
    x  (B,1,T,H,W)
      -> stem + PreActBottleneck3D x depth        (B,D,T,H',W')   temporal stride 1
      -> spatial-only mean over (H',W')           (B,T,D)         one token per time slice
      -> + learned position + boundary distances  (B,T,D)
      -> 1 pre-LN self-attention block + FFN      (B,T,D)         attention matrix T x T
      -> 2 learned boundary queries cross-attend  (B,2,D) -> z_L, z_R
         and a mean over time                     (B,D)   -> z_bulk
      -> MLP([z_L, z_R, z_bulk])                  (B,)            one logit

Division of labour: the CNN sees local spacetime geometry (detector pairs, short
error chains); the attention integrates non-locally along time, where the two
missing layers are.

Why these choices for this problem specifically
-----------------------------------------------
* **Temporal stride stays 1 everywhere.** The whole question is what the bulk
  says about the two absent temporal boundaries, so the time axis is the one
  axis that must not be pooled away before the attention runs. Spatial
  downsampling is available (`spatial_stride_stages`) but defaults to OFF: at
  H x W between 4x5 and 8x9, one (1,2,2) stage already takes d=5 down to 2x3,
  and a logical chain is only ~d cells long, so the resolution is worth more
  than the saving. Turn it on for larger lattices.
* **Tokens are time slices**, so attention is O(T^2) = O(d^2) with T in {4,6,8}
  -- a 4x4..8x8 attention matrix. The overhead is negligible next to the 3D
  convolutions by construction, which was the design goal.
* **Explicit boundary distances** d_L(t) = t and d_R(t) = T-1-t are fed
  alongside the learned position embedding. A learned absolute embedding cannot
  express "how far am I from the missing layer" in a way that survives a change
  of T (T grows with d), whereas the normalised distances can.
* **Two separate queries** rather than one: the two missing layers are not the
  same physical object. The initial layer hides preparation faults; the final
  layer hides readout errors, which are the ones that can flip the logical. A
  single query would have to average two different jobs.
* **z_bulk is kept** in the concatenation so the attention path strictly *adds*
  to the baseline's global-average feature rather than replacing it.

The residual block is imported from the project's own
`neural_postselection/model.py`, so `--arch cnn` and `--arch cnn_attn` share a
byte-identical backbone and the ablation isolates the attention.
"""
from __future__ import annotations
from pathlib import Path

import math
import sys
from dataclasses import dataclass

import torch
from torch import nn

NP_DIR = str(Path(__file__).resolve().parents[1] / "logical_0_preparation/neural_postselection")
if NP_DIR not in sys.path:
    sys.path.insert(0, NP_DIR)

from model import PreActBottleneck3D, _num_groups  # noqa: E402


@dataclass(frozen=True)
class AttnModelConfig:
    arch: str = "cnn_attn"           # "cnn" (ablation baseline) or "cnn_attn"
    hidden_channels: int = 128       # D
    depth: int = 8                   # residual blocks
    bottleneck_ratio: int = 4
    kernel_size: int = 3
    dropout: float = 0.0
    spatial_stride_stages: int = 0   # number of (1,2,2) downsampling stages
    n_heads: int = 4
    ffn_ratio: int = 2               # FFN hidden = ffn_ratio * D  (2 -> 256 at D=128)
    max_time: int = 32               # position-embedding table size
    head_hidden: int = 128


class TemporalBlock(nn.Module):
    """One pre-LN self-attention block over time, then an FFN. H' = H + MHA(LN H)."""

    def __init__(self, dim: int, n_heads: int, ffn_hidden: int, dropout: float) -> None:
        super().__init__()
        self.norm_attn = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, n_heads, dropout=dropout, batch_first=True,
        )
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_hidden),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(ffn_hidden, dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.norm_attn(h)
        h = h + self.attn(z, z, z, need_weights=False)[0]
        return h + self.ffn(self.norm_ffn(h))


class BoundaryQueryPool(nn.Module):
    """Two learned queries q_L, q_R cross-attending to the temporal sequence.

    Both queries share one MultiheadAttention so the pool costs a single
    (B, 2, T) attention instead of two passes.
    """

    def __init__(self, dim: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(2, dim) * dim ** -0.5)
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_q = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, n_heads, dropout=dropout, batch_first=True,
        )

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = h.shape[0]
        kv = self.norm_kv(h)
        q = self.norm_q(self.queries).unsqueeze(0).expand(b, -1, -1)
        pooled = self.attn(q, kv, kv, need_weights=False)[0]      # (B, 2, D)
        return pooled[:, 0], pooled[:, 1]


class CNNTemporalAttention(nn.Module):
    """3D CNN backbone + optional temporal attention head."""

    def __init__(self, config: AttnModelConfig) -> None:
        super().__init__()
        if config.arch not in {"cnn", "cnn_attn"}:
            raise ValueError("arch must be 'cnn' or 'cnn_attn'")
        if config.hidden_channels % config.n_heads:
            raise ValueError("hidden_channels must be divisible by n_heads")
        self.config = config
        d_model = config.hidden_channels
        bottleneck = max(1, d_model // config.bottleneck_ratio)
        residual_scale = 1.0 / math.sqrt(2.0 * config.depth)
        pad = config.kernel_size // 2

        self.stem = nn.Conv3d(1, d_model, config.kernel_size, padding=pad, bias=True)

        # residual trunk, with optional (1,2,2) spatial downsampling stages
        blocks: list[nn.Module] = []
        stride_at = set()
        if config.spatial_stride_stages > 0:
            step = max(1, config.depth // (config.spatial_stride_stages + 1))
            stride_at = {min(config.depth - 1, step * (i + 1))
                         for i in range(config.spatial_stride_stages)}
        for i in range(config.depth):
            blocks.append(
                PreActBottleneck3D(
                    d_model,
                    bottleneck_channels=bottleneck,
                    kernel_size=config.kernel_size,
                    residual_scale=residual_scale,
                    dropout=config.dropout,
                )
            )
            if i in stride_at:
                blocks.append(
                    nn.Conv3d(d_model, d_model, kernel_size=(1, 3, 3),
                              stride=(1, 2, 2), padding=(0, 1, 1), bias=False)
                )
        self.backbone = nn.Sequential(*blocks)
        self.norm = nn.GroupNorm(_num_groups(d_model), d_model)
        self.activation = nn.SiLU()

        if config.arch == "cnn_attn":
            self.pos = nn.Embedding(config.max_time, d_model)
            nn.init.normal_(self.pos.weight, std=0.02)
            # [d_L, d_R, 1/(1+d_L), 1/(1+d_R)], all normalised by T
            self.boundary_proj = nn.Linear(4, d_model)
            self.temporal = TemporalBlock(
                d_model, config.n_heads, config.ffn_ratio * d_model, config.dropout,
            )
            self.boundary_pool = BoundaryQueryPool(d_model, config.n_heads, config.dropout)
            head_in = 3 * d_model
        else:
            head_in = d_model

        self.head = nn.Sequential(
            nn.Linear(head_in, config.head_hidden),
            nn.SiLU(),
            nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity(),
            nn.Linear(config.head_hidden, 1),
        )

    def _boundary_features(self, t_len: int, device, dtype) -> torch.Tensor:
        t = torch.arange(t_len, device=device, dtype=dtype)
        d_left = t
        d_right = (t_len - 1) - t
        scale = max(t_len - 1, 1)
        return torch.stack(
            [d_left / scale, d_right / scale, 1.0 / (1.0 + d_left), 1.0 / (1.0 + d_right)],
            dim=-1,
        )                                                          # (T, 4)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError("expected input shape (batch, 1, time, rows, cols)")

        f = self.activation(self.norm(self.backbone(self.stem(x))))   # (B,D,T,H',W')

        if self.config.arch == "cnn":
            z = f.mean(dim=(2, 3, 4))                                 # (B,D)
            return {"confidence_logit": self.head(z).squeeze(-1)}

        h = f.mean(dim=(3, 4)).transpose(1, 2)                        # (B,T,D)
        t_len = h.shape[1]
        if t_len > self.config.max_time:
            raise ValueError(f"T={t_len} exceeds max_time={self.config.max_time}")
        idx = torch.arange(t_len, device=h.device)
        h = h + self.pos(idx).unsqueeze(0)
        h = h + self.boundary_proj(
            self._boundary_features(t_len, h.device, h.dtype)
        ).unsqueeze(0)

        h = self.temporal(h)                                          # (B,T,D)
        z_left, z_right = self.boundary_pool(h)                       # (B,D) each
        z_bulk = h.mean(dim=1)                                        # (B,D)
        z = torch.cat([z_left, z_right, z_bulk], dim=-1)              # (B,3D)
        return {"confidence_logit": self.head(z).squeeze(-1)}


def build_model(config: AttnModelConfig) -> CNNTemporalAttention:
    return CNNTemporalAttention(config)
