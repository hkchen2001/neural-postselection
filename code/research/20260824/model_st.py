"""CNN + full coarse-spacetime attention for the 3D DEM (model C).

    local convolution -> coarse feature map -> global self-attention -> logit

The CNN extracts local detector / error-chain structure; the attention performs
the sample-dependent global association between separated spacetime regions that
matching-style decoding needs. Unlike `model_attn.py` (model B), the spatial axes
are NOT averaged away before attention -- every token is a coarse spacetime
location (t, x, y).

Input, after `--drop-initial-layer --drop-final-layer`:

    x : (B, 1, T, H, W),  T = H = d-1, W = d
    d=5 (B,1,4,4,5)   d=7 (B,1,6,6,7)   d=9 (B,1,8,8,9)

Shapes (d=9, one spatial downsample, D=192):

    x            (B,   1, 8, 8, 9)
    stem         (B,  64, 8, 8, 9)
    stage 0      (B,  64, 8, 8, 9)
    downsample   (B, 128, 8, 4, 5)     stride (1,2,2) -- temporal resolution kept
    stage 1      (B, 128, 8, 4, 5)
    stage 2      (B, 192, 8, 4, 5)
    tokens       (B, 160, 192)         N = T*H'*W' = 8*4*5
    attention    (B, 160, 192)         full (t,x,y) <-> (t',x',y')
    GAP + MLP    (B,)                  one logit

Token counts with one spatial downsample stay small enough for full attention at
every distance of interest: N = 24 / 72 / 160 / 300 / 504 / 784 for
d = 5 / 7 / 9 / 11 / 13 / 15. `downsample_stages` is configurable for larger d.

Architectures:
    st_attn   the model above (C)
    st_cnn    the SAME trunk with the attention removed -- the parameter-matched
              pure-CNN control (widen/deepen the trunk to absorb the difference)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def _groups(c: int, preferred: int = 8) -> int:
    g = min(preferred, c)
    while c % g:
        g -= 1
    return g


@dataclass(frozen=True)
class STConfig:
    arch: str = "st_attn"                   # "st_attn" | "st_cnn"
    stem_channels: int = 64
    stage_widths: tuple = (64, 128, 192)
    blocks_per_stage: tuple = (2, 2, 2)
    downsample_stages: tuple = (1,)         # stage indices entered with (1,2,2)
    d_model: int = 192
    n_heads: int = 6
    n_attn_blocks: int = 2
    ffn_dim: int = 512
    head_hidden: int = 192
    dropout: float = 0.0
    kernel_size: int = 3
    max_len: int = 32                       # positional table size per axis


class PreActResBlock3D(nn.Module):
    """GN-SiLU-Conv3d(k) twice, residual. Temporal stride is always 1."""

    def __init__(self, ch: int, kernel: int, dropout: float, scale: float) -> None:
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.GroupNorm(_groups(ch), ch), nn.SiLU(),
            nn.Conv3d(ch, ch, kernel, padding=pad, bias=False),
            nn.GroupNorm(_groups(ch), ch), nn.SiLU(),
            nn.Dropout3d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv3d(ch, ch, kernel, padding=pad, bias=False),
        )
        self.scale = scale

    def forward(self, x):
        return x + self.scale * self.net(x)


class SpacetimeBlock(nn.Module):
    """Pre-LN transformer block over spacetime tokens; fused SDPA by default."""

    def __init__(self, dim: int, n_heads: int, ffn: int, dropout: float) -> None:
        super().__init__()
        if dim % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.h, self.dh = n_heads, dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn), nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(ffn, dim),
        )
        self.p = dropout
        self.last_attn = None               # only populated when dumping

    def forward(self, z, dump: bool = False):
        B, N, D = z.shape
        q, k, v = self.qkv(self.norm1(z)).chunk(3, dim=-1)
        q, k, v = (t.view(B, N, self.h, self.dh).transpose(1, 2) for t in (q, k, v))
        if dump:
            a = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.dh), dim=-1)
            self.last_attn = a.detach()
            o = a @ v
        else:
            o = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.p if self.training else 0.0)
        z = z + self.proj(o.transpose(1, 2).reshape(B, N, D))
        return z + self.ffn(self.norm2(z))


class CNNSpacetimeAttention(nn.Module):
    def __init__(self, config: STConfig) -> None:
        super().__init__()
        if config.arch not in ("st_attn", "st_cnn"):
            raise ValueError("arch must be st_attn or st_cnn")
        self.config = c = config
        k, pad = c.kernel_size, c.kernel_size // 2
        scale = 1.0 / math.sqrt(2.0 * max(sum(c.blocks_per_stage), 1))

        self.stem = nn.Conv3d(1, c.stem_channels, k, padding=pad, bias=True)
        layers: list[nn.Module] = []
        prev = c.stem_channels
        for si, (w, nb) in enumerate(zip(c.stage_widths, c.blocks_per_stage)):
            stride = (1, 2, 2) if si in c.downsample_stages else (1, 1, 1)
            if prev != w or stride != (1, 1, 1):
                layers.append(nn.Conv3d(prev, w, k, stride=stride, padding=pad, bias=False))
            layers += [PreActResBlock3D(w, k, c.dropout, scale) for _ in range(nb)]
            prev = w
        self.trunk = nn.Sequential(*layers)
        self.norm = nn.GroupNorm(_groups(prev), prev)
        self.act = nn.SiLU()
        self.to_tokens = (nn.Conv3d(prev, c.d_model, 1, bias=False)
                          if prev != c.d_model else nn.Identity())

        if c.arch == "st_attn":
            self.pos_t = nn.Embedding(c.max_len, c.d_model)
            self.pos_x = nn.Embedding(c.max_len, c.d_model)
            self.pos_y = nn.Embedding(c.max_len, c.d_model)
            for e in (self.pos_t, self.pos_x, self.pos_y):
                nn.init.normal_(e.weight, std=0.02)
            self.boundary = nn.Sequential(
                nn.Linear(4, c.d_model), nn.GELU(), nn.Linear(c.d_model, c.d_model))
            self.blocks = nn.ModuleList([
                SpacetimeBlock(c.d_model, c.n_heads, c.ffn_dim, c.dropout)
                for _ in range(c.n_attn_blocks)])
            self.norm_out = nn.LayerNorm(c.d_model)
        self.head = nn.Sequential(
            nn.Linear(c.d_model, c.head_hidden), nn.SiLU(),
            nn.Dropout(c.dropout) if c.dropout > 0 else nn.Identity(),
            nn.Linear(c.head_hidden, 1))
        self.dump_attention = False

    def _boundary_feats(self, T, device, dtype):
        t = torch.arange(T, device=device, dtype=dtype)
        dl, dr = t, (T - 1) - t
        s = max(T - 1, 1)
        return torch.stack([dl / s, dr / s, 1.0 / (1.0 + dl), 1.0 / (1.0 + dr)], -1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError("expected (batch, 1, time, rows, cols)")
        f = self.to_tokens(self.act(self.norm(self.trunk(self.stem(x)))))
        B, D, T, H, W = f.shape
        if self.config.arch == "st_cnn":
            return {"confidence_logit": self.head(f.mean(dim=(2, 3, 4))).squeeze(-1)}

        z = f.flatten(2).transpose(1, 2)                    # (B, N, D), N = T*H*W
        dev = z.device
        et = self.pos_t(torch.arange(T, device=dev))[:, None, None, :]
        ex = self.pos_x(torch.arange(H, device=dev))[None, :, None, :]
        ey = self.pos_y(torch.arange(W, device=dev))[None, None, :, :]
        bd = self.boundary(self._boundary_feats(T, dev, z.dtype))[:, None, None, :]
        z = z + (et + ex + ey + bd).reshape(1, T * H * W, D).to(z.dtype)

        for blk in self.blocks:
            z = blk(z, dump=self.dump_attention)
        return {"confidence_logit": self.head(self.norm_out(z).mean(dim=1)).squeeze(-1)}

    def attention_maps(self):
        """List of (B, heads, N, N) per block, after forward with dump_attention."""
        return [b.last_attn for b in self.blocks] if self.config.arch == "st_attn" else []


def build_model(config: STConfig) -> CNNSpacetimeAttention:
    return CNNSpacetimeAttention(config)
