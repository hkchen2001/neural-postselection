"""p-conditioned spacetime gate: the 20260824 st_attn / st_cnn model with the
physical error rate p fed in the way denoisers take a known noise level.

Two mechanisms, both keyed on the log-odds of one error,

    s(p)   = log(p / (1 - p))                 standardised over the training rates
    lam(p) = log((1 - p) / p)                 the cost of one error (MWPM edge weight)

1. Output preconditioning (EDM-style c_out).  The head emits a dimensionless
   quantity a(v, p) in units of lam(p_ref) plus a correction b(v, p):

       logit(v, p) = lam(p) / lam(p_ref) * a(v, p) + b(v, p)

   For a fixed visible volume v the true log-odds is lam(p) * gap(v) plus an
   entropic term that is nearly p-independent at low p, so the known factor
   carries most of the p dependence and the network learns only the bending.

2. FiLM / adaptive-norm conditioning inside the network (diffusion-U-Net
   style): e = MLP(s) modulates every GroupNorm in the trunk and every
   LayerNorm in the attention blocks as x * (1 + gamma(e)) + beta(e), with a
   (1 + alpha(e)) gate on each attention residual branch.

Every conditioning Linear is ZERO-initialised and the base state-dict keys are
identical to model_st's, so a 20260903 perfect-readout st_attn checkpoint
loads with strict=False and, at p = p_ref, the conditioned model is bitwise
the gate it started from (smoke_film.py proves this).  At any other p the
init model is the same gate rescaled by lam(p)/lam(p_ref), a monotone map
that leaves every fixed-p ranking unchanged.

Arms (config.cond):
    film   trunk + attention FiLM, alpha gates, head_ent(cat[h, e])   (the model)
    head   no FiLM inside; only the lam scaling and b = head_ent(cat[h, e])
    none   lam scaling and b = head_ent(e): the rescaled current gate plus a
           p-only offset (the null hypothesis: p never reorders syndromes)

forward(x, p): x (B, 1, T, H, W) float, p (B,) float or a python float.
Returns {"confidence_logit", "gap_units" (= a), "entropy_term" (= b), "lam_scale"}.
"""
from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO / "20260824") not in sys.path:
    sys.path.insert(0, str(REPO / "20260824"))
from model_st import STConfig, _groups  # noqa: E402

P_TRAIN_DEFAULT = (0.025, 0.02, 0.015, 0.01, 0.005)
COND_ARMS = ("film", "head", "none")
COND_PREFIXES = ("pcond.", "head_ent.", "film_trunk.")
COND_MARKERS = (".film1.", ".film2.", ".gate1.", ".gate2.")


def log_odds(p: torch.Tensor) -> torch.Tensor:
    return torch.log(p / (1.0 - p))


def lam(p: torch.Tensor) -> torch.Tensor:
    """Cost of one error, log((1-p)/p) > 0 for p < 1/2."""
    return -log_odds(p)


def standardisation(p_train) -> tuple[float, float]:
    s = torch.tensor([math.log(p / (1 - p)) for p in p_train], dtype=torch.float64)
    std = float(s.std(unbiased=False)) if len(p_train) > 1 else 1.0
    return float(s.mean()), (std if std > 0 else 1.0)


@dataclass(frozen=True)
class FiLMConfig:
    arch: str = "st_attn_film"                 # constant tag for load_checkpoint_arch-style dispatch
    st: dict = field(default_factory=lambda: asdict(STConfig()))   # the base trunk (arch st_attn | st_cnn)
    cond: str = "film"                         # film | head | none
    d_cond: int = 64
    p_ref: float = 0.025                       # rate the init gate was trained at; lam scale = 1 there
    p_train: tuple = P_TRAIN_DEFAULT
    s_mean: float = 0.0                        # standardisation of log-odds over p_train
    s_std: float = 1.0

    @staticmethod
    def make(st: STConfig | dict, cond: str = "film", d_cond: int = 64, p_ref: float = 0.025,
             p_train=P_TRAIN_DEFAULT) -> "FiLMConfig":
        if cond not in COND_ARMS:
            raise ValueError(f"cond must be one of {COND_ARMS}, got {cond!r}")
        st_dict = asdict(st) if isinstance(st, STConfig) else dict(st)
        m, s = standardisation(tuple(p_train))
        return FiLMConfig(st=st_dict, cond=cond, d_cond=d_cond, p_ref=float(p_ref),
                          p_train=tuple(float(p) for p in p_train), s_mean=m, s_std=s)

    @property
    def st_config(self) -> STConfig:
        st = dict(self.st)
        for k in ("stage_widths", "blocks_per_stage", "downsample_stages"):
            if k in st:
                st[k] = tuple(st[k])
        return STConfig(**st)


class FiLM(nn.Module):
    """x * (1 + gamma(e)) + beta(e), zero-initialised => identity at start."""

    def __init__(self, d_cond: int, ch: int, enabled: bool) -> None:
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.lin = nn.Linear(d_cond, 2 * ch)
            nn.init.zeros_(self.lin.weight)
            nn.init.zeros_(self.lin.bias)

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        g, b = self.lin(e).to(x.dtype).chunk(2, dim=-1)
        if x.ndim == 5:                                      # (B, C, T, H, W)
            g, b = g[:, :, None, None, None], b[:, :, None, None, None]
        else:                                                # (B, N, D) tokens
            g, b = g[:, None, :], b[:, None, :]
        return x * (1.0 + g) + b


class ResGate(nn.Module):
    """(1 + alpha(e)) scale on a residual branch, zero-initialised => 1 at start."""

    def __init__(self, d_cond: int, dim: int, enabled: bool) -> None:
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.lin = nn.Linear(d_cond, dim)
            nn.init.zeros_(self.lin.weight)
            nn.init.zeros_(self.lin.bias)

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return h
        return h * (1.0 + self.lin(e).to(h.dtype)[:, None, :])


class FiLMResBlock3D(nn.Module):
    """model_st.PreActResBlock3D with a FiLM after each GroupNorm; same `net.*` keys."""

    def __init__(self, ch: int, kernel: int, dropout: float, scale: float,
                 d_cond: int, enabled: bool) -> None:
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.GroupNorm(_groups(ch), ch), nn.SiLU(),
            nn.Conv3d(ch, ch, kernel, padding=pad, bias=False),
            nn.GroupNorm(_groups(ch), ch), nn.SiLU(),
            nn.Dropout3d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv3d(ch, ch, kernel, padding=pad, bias=False),
        )
        self.film1 = FiLM(d_cond, ch, enabled)
        self.film2 = FiLM(d_cond, ch, enabled)
        self.scale = scale

    def forward(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        n = self.net
        h = n[2](n[1](self.film1(n[0](x), e)))
        h = n[6](n[5](n[4](self.film2(n[3](h), e))))
        return x + self.scale * h


class FiLMSpacetimeBlock(nn.Module):
    """model_st.SpacetimeBlock with adaptive LayerNorms and gated residuals; same keys."""

    def __init__(self, dim: int, n_heads: int, ffn: int, dropout: float,
                 d_cond: int, enabled: bool) -> None:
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
        self.film1 = FiLM(d_cond, dim, enabled)
        self.film2 = FiLM(d_cond, dim, enabled)
        self.gate1 = ResGate(d_cond, dim, enabled)
        self.gate2 = ResGate(d_cond, dim, enabled)

    def forward(self, z: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        B, N, D = z.shape
        q, k, v = self.qkv(self.film1(self.norm1(z), e)).chunk(3, dim=-1)
        q, k, v = (t.view(B, N, self.h, self.dh).transpose(1, 2) for t in (q, k, v))
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0)
        z = z + self.gate1(self.proj(o.transpose(1, 2).reshape(B, N, D)), e)
        return z + self.gate2(self.ffn(self.film2(self.norm2(z), e)), e)


class FiLMGate(nn.Module):
    def __init__(self, config: FiLMConfig) -> None:
        super().__init__()
        if config.cond not in COND_ARMS:
            raise ValueError(f"cond must be one of {COND_ARMS}")
        self.config = config
        c = config.st_config
        if c.arch not in ("st_attn", "st_cnn"):
            raise ValueError("base arch must be st_attn or st_cnn")
        self.base_arch = c.arch
        film = config.cond == "film"
        dc = config.d_cond
        k, pad = c.kernel_size, c.kernel_size // 2
        scale = 1.0 / math.sqrt(2.0 * max(sum(c.blocks_per_stage), 1))

        # ---- base trunk, keys identical to model_st.CNNSpacetimeAttention ----
        self.stem = nn.Conv3d(1, c.stem_channels, k, padding=pad, bias=True)
        layers: list[nn.Module] = []
        prev = c.stem_channels
        for si, (w, nb) in enumerate(zip(c.stage_widths, c.blocks_per_stage)):
            stride = (1, 2, 2) if si in c.downsample_stages else (1, 1, 1)
            if prev != w or stride != (1, 1, 1):
                layers.append(nn.Conv3d(prev, w, k, stride=stride, padding=pad, bias=False))
            layers += [FiLMResBlock3D(w, k, c.dropout, scale, dc, film) for _ in range(nb)]
            prev = w
        self.trunk = nn.ModuleList(layers)
        self.norm = nn.GroupNorm(_groups(prev), prev)
        self.film_trunk = FiLM(dc, prev, film)
        self.act = nn.SiLU()
        self.to_tokens = (nn.Conv3d(prev, c.d_model, 1, bias=False)
                          if prev != c.d_model else nn.Identity())
        if c.arch == "st_attn":
            self.pos_t = nn.Embedding(c.max_len, c.d_model)
            self.pos_x = nn.Embedding(c.max_len, c.d_model)
            self.pos_y = nn.Embedding(c.max_len, c.d_model)
            for emb in (self.pos_t, self.pos_x, self.pos_y):
                nn.init.normal_(emb.weight, std=0.02)
            self.boundary = nn.Sequential(
                nn.Linear(4, c.d_model), nn.GELU(), nn.Linear(c.d_model, c.d_model))
            self.blocks = nn.ModuleList([
                FiLMSpacetimeBlock(c.d_model, c.n_heads, c.ffn_dim, c.dropout, dc, film)
                for _ in range(c.n_attn_blocks)])
            self.norm_out = nn.LayerNorm(c.d_model)
        self.head = nn.Sequential(                      # a(v, p): the pretrained head
            nn.Linear(c.d_model, c.head_hidden), nn.SiLU(),
            nn.Dropout(c.dropout) if c.dropout > 0 else nn.Identity(),
            nn.Linear(c.head_hidden, 1))

        # ---- conditioning ----
        self.pcond = nn.Sequential(nn.Linear(1, dc), nn.SiLU(), nn.Linear(dc, dc))
        ent_in = dc if config.cond == "none" else c.d_model + dc
        self.head_ent = nn.Sequential(nn.Linear(ent_in, c.head_hidden), nn.SiLU(),
                                      nn.Linear(c.head_hidden, 1))
        nn.init.zeros_(self.head_ent[-1].weight)
        nn.init.zeros_(self.head_ent[-1].bias)
        self.register_buffer("lam_ref", torch.tensor(float(-math.log(config.p_ref / (1 - config.p_ref)))),
                             persistent=False)

    # ------------------------------------------------------------------
    def _boundary_feats(self, T, device, dtype):
        t = torch.arange(T, device=device, dtype=dtype)
        dl, dr = t, (T - 1) - t
        s = max(T - 1, 1)
        return torch.stack([dl / s, dr / s, 1.0 / (1.0 + dl), 1.0 / (1.0 + dr)], -1)

    def embed_p(self, p: torch.Tensor) -> torch.Tensor:
        s = (log_odds(p.float()) - self.config.s_mean) / self.config.s_std
        return self.pcond(s[:, None])

    def forward(self, x: torch.Tensor, p: torch.Tensor | float) -> dict[str, torch.Tensor]:
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError("expected (batch, 1, time, rows, cols)")
        B = x.shape[0]
        if not torch.is_tensor(p):
            p = torch.full((B,), float(p), device=x.device, dtype=torch.float32)
        p = p.to(device=x.device, dtype=torch.float32).reshape(-1)
        if p.numel() == 1 and B != 1:
            p = p.expand(B)
        if p.numel() != B:
            raise ValueError(f"p must have one entry per shot, got {p.numel()} for batch {B}")
        e = self.embed_p(p)

        f = self.stem(x)
        for m in self.trunk:
            f = m(f, e) if isinstance(m, FiLMResBlock3D) else m(f)
        f = self.to_tokens(self.act(self.film_trunk(self.norm(f), e)))
        if self.base_arch == "st_cnn":
            h = f.mean(dim=(2, 3, 4))
        else:
            _, D, T, H, W = f.shape
            z = f.flatten(2).transpose(1, 2)
            dev = z.device
            et = self.pos_t(torch.arange(T, device=dev))[:, None, None, :]
            ex = self.pos_x(torch.arange(H, device=dev))[None, :, None, :]
            ey = self.pos_y(torch.arange(W, device=dev))[None, None, :, :]
            bd = self.boundary(self._boundary_feats(T, dev, z.dtype))[:, None, None, :]
            z = z + (et + ex + ey + bd).reshape(1, T * H * W, D).to(z.dtype)
            for blk in self.blocks:
                z = blk(z, e)
            h = self.norm_out(z).mean(dim=1)

        a = self.head(h).squeeze(-1)
        ent_in = e if self.config.cond == "none" else torch.cat([h, e.to(h.dtype)], dim=-1)
        b = self.head_ent(ent_in).squeeze(-1)
        scale = (lam(p) / self.lam_ref).to(a.dtype)
        return {"confidence_logit": scale * a + b, "gap_units": a, "entropy_term": b,
                "lam_scale": scale}

    def cond_parameters(self):
        return [p for n, p in self.named_parameters() if is_cond_key(n)]


def is_cond_key(name: str) -> bool:
    return name.startswith(COND_PREFIXES) or any(m in name for m in COND_MARKERS)


def build_model(config: FiLMConfig) -> FiLMGate:
    return FiLMGate(config)


def load_base_state(model: FiLMGate, ckpt_path: Path | str, map_location="cpu") -> list[str]:
    """Load a model_st (st_attn / st_cnn) checkpoint into the base keys.

    Returns the list of keys left at their init (must all be conditioning keys)."""
    ck = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    state = ck["uncompiled_model_state_dict"] if "uncompiled_model_state_dict" in ck else ck["model_state_dict"]
    res = model.load_state_dict(state, strict=False)
    if res.unexpected_keys:
        raise RuntimeError(f"base checkpoint has keys the FiLM gate lacks: {res.unexpected_keys[:5]}")
    bad = [k for k in res.missing_keys if not is_cond_key(k)]
    if bad:
        raise RuntimeError(f"base checkpoint did not cover non-conditioning keys: {bad[:5]}")
    return list(res.missing_keys)


def load_film_checkpoint(path: Path | str, device: torch.device | str = "cpu") -> tuple[FiLMGate, dict]:
    """Rebuild a FiLM gate from its own checkpoint (the analogue of load_checkpoint_arch)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(ck["model_config"])
    cfg["p_train"] = tuple(cfg.get("p_train", P_TRAIN_DEFAULT))
    model = build_model(FiLMConfig(**cfg)).to(device)
    model.load_state_dict(ck["uncompiled_model_state_dict"] if "uncompiled_model_state_dict" in ck
                          else ck["model_state_dict"])
    model.eval()
    return model, ck


class BoundP(nn.Module):
    """model(x) -> model(x, p) for evaluators that call the gate with the input only."""

    def __init__(self, gate: FiLMGate, p: float) -> None:
        super().__init__()
        self.gate = gate
        self.register_buffer("p", torch.tensor(float(p)))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.gate(x, self.p.expand(x.shape[0]))


def bind_p(gate: FiLMGate, p: float) -> BoundP:
    return BoundP(gate, p)
