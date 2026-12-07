"""Train the p-conditioned gate (model_film.FiLMGate) on the 20260915 mixed-p shards.

    python train_film.py --d 5 --data-dir $S/20260915/data_mixed \\
        --init-ckpt $S/20260903/models_st_pf_p025/d5_st_attn.pt --cond film \\
        --output $S/20260916/models_film/d5_film.pt --batch-per-cell 800 --epochs 4 ...

Objective: per-shot class-weighted BCE with the FIXED per-cell weights of
data_mixed.class_weights (population balanced BCE at every p), batches
cell-uniform (batch_per_cell shots from each of the five rates).

Init: --init-ckpt loads a model_st checkpoint into the base keys (the
conditioning starts at zero, so the model IS that gate at p_ref); without it
the base is built from the 20260828 st_attn config and trained from scratch.

Checkpoints (same keys as 20260824/train_attn.py, plus model_config being a
FiLMConfig): <output> = best validation loss, <output>.last.pt = rolling
(epoch granularity, --auto-resume continues from it), <output>.json summary.
Per epoch the log prints train/val loss, val loss + balanced accuracy PER
CELL, and the empty-bulk logit at every training p.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (HERE, REPO / "20260824"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from data_mixed import build_mixed_loader, class_weights, discover_cells, split_cells  # noqa: E402
from model_film import (COND_ARMS, P_TRAIN_DEFAULT, FiLMConfig, build_model,  # noqa: E402
                        is_cond_key, load_base_state)
from model_st import STConfig  # noqa: E402

DEFAULT_ST = dict(arch="st_attn", stage_widths=(64, 96, 128), blocks_per_stage=(2, 2, 3),
                  downsample_stages=(1,), d_model=192, n_heads=6, ffn_dim=512, head_hidden=192)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--p-train", default=",".join(f"{p:g}" for p in P_TRAIN_DEFAULT),
                    help="cells to train on (all must exist)")
    ap.add_argument("--n-val-shards", type=int, default=1, help="held-out shards per cell (highest IDs)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=Path, default=None, help="model_st checkpoint for the base keys")
    ap.add_argument("--cond", choices=COND_ARMS, default="film")
    ap.add_argument("--d-cond", type=int, default=64)
    ap.add_argument("--p-ref", type=float, default=0.025)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-per-cell", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lr-schedule", default="cosine", choices=("const", "cosine"))
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--lr-decay-start", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="stop every epoch after this many updates (smoke)")
    ap.add_argument("--val-max-batches", type=int, default=0, help="cap validation batches (smoke)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="off", choices=("off", "bf16"))
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--prefetch-factor", type=int, default=2)
    ap.add_argument("--auto-resume", action="store_true")
    return ap.parse_args()


def empty_logits(model, d: int, p_values, device) -> dict[float, float]:
    x = torch.zeros((1, 1, d - 1, d - 1, d), device=device)   # visible volume: R+1 layers minus initial and final
    out = {}
    with torch.no_grad():
        for p in p_values:
            out[p] = float(model(x, torch.tensor([p], device=device))["confidence_logit"].float().reshape(()))
    return out


def main() -> None:
    a = parse_args()
    if a.epochs <= 0:
        raise ValueError("--epochs must be positive")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    amp = torch.bfloat16 if (a.amp == "bf16" and device.type == "cuda") else None
    p_train = tuple(float(v) for v in a.p_train.split(",") if v.strip())

    # ---- data ----
    cells = discover_cells(a.data_dir, a.d, p_train)
    train_cells, val_cells = split_cells(cells, a.n_val_shards)
    weights = class_weights(train_cells)
    n_cells = len(train_cells)
    print(f"[film] d={a.d} cells={[f'{p:g}' for p in train_cells]} train_shards={[len(v) for v in train_cells.values()]} "
          f"val_shards={[len(v) for v in val_cells.values()]} batch={a.batch_per_cell}x{n_cells}={a.batch_per_cell * n_cells}",
          flush=True)
    for p, (w1, w0) in weights.items():
        print(f"[film]   p={p:g}: w_correct={w1:.4f} w_wrong={w0:.4f}", flush=True)
    pin = device.type == "cuda"
    train_loader = build_mixed_loader(train_cells, batch_per_cell=a.batch_per_cell, shuffle=True, seed=a.seed,
                                      num_workers=a.num_workers, pin_memory=pin, prefetch_factor=a.prefetch_factor)
    val_loader = (build_mixed_loader(val_cells, batch_per_cell=a.batch_per_cell, shuffle=False, seed=0,
                                     num_workers=a.num_workers, pin_memory=pin, prefetch_factor=a.prefetch_factor)
                  if a.n_val_shards > 0 else None)
    cell_p = torch.tensor(list(train_cells.keys()), dtype=torch.float32, device=device)
    w1_t = torch.tensor([weights[p][0] for p in train_cells], dtype=torch.float32, device=device)
    w0_t = torch.tensor([weights[p][1] for p in train_cells], dtype=torch.float32, device=device)

    # ---- model ----
    if a.init_ckpt is not None:
        ck = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
        st_cfg = STConfig(**ck["model_config"])
        del ck
    else:
        st_cfg = STConfig(**DEFAULT_ST)
    config = FiLMConfig.make(st_cfg, cond=a.cond, d_cond=a.d_cond, p_ref=a.p_ref, p_train=p_train)
    raw = build_model(config).to(device)
    if a.init_ckpt is not None:
        missing = load_base_state(raw, a.init_ckpt)
        print(f"[film] init base from {a.init_ckpt} ({len(missing)} conditioning tensors left at zero-init)", flush=True)
    n_params = sum(p.numel() for p in raw.parameters())
    n_cond = sum(p.numel() for n, p in raw.named_parameters() if is_cond_key(n))
    if a.channels_last:
        raw = raw.to(memory_format=torch.channels_last_3d)
    model = torch.compile(raw) if a.compile else raw
    opt = torch.optim.AdamW(raw.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    print(f"[film] cond={a.cond} base={st_cfg.arch} params={n_params:,} (conditioning {n_cond:,}) p_ref={a.p_ref} "
          f"s_mean={config.s_mean:.4f} s_std={config.s_std:.4f} device={device} amp={a.amp} compile={a.compile} "
          f"channels_last={a.channels_last} workers={a.num_workers}", flush=True)
    print(f"[film] empty-bulk logit at init: " + " ".join(f"p={p:g}:{z:+.4f}" for p, z in
                                                          empty_logits(raw, a.d, p_train, device).items()), flush=True)

    # ---- resume ----
    best_val, start_epoch = float("inf"), 1
    last_path = a.output.with_name(a.output.stem + ".last" + a.output.suffix)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.auto_resume and last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=False)
        if st["model_config"].get("cond") != a.cond:
            raise SystemExit(f"{last_path} was trained with cond={st['model_config'].get('cond')}, refusing cond={a.cond}")
        raw.load_state_dict(st["uncompiled_model_state_dict"])
        opt.load_state_dict(st["optimizer_state_dict"])
        start_epoch, best_val = int(st["epoch_completed"]) + 1, float(st["best_loss"])
        print(f"[film] auto-resume {last_path}: completed_epoch={st['epoch_completed']} best={best_val:.6g}", flush=True)
        if start_epoch > a.epochs:
            print("[film] nothing to do", flush=True)
            return
    elif a.auto_resume:
        print(f"[film] auto-resume: no {last_path}, starting at epoch 1", flush=True)

    def lr_at(epoch: int) -> float:
        if a.lr_schedule == "const" or epoch <= a.lr_decay_start:
            return a.lr
        span = max(a.epochs - a.lr_decay_start, 1)
        frac = min((epoch - a.lr_decay_start) / span, 1.0)
        return a.lr_min + 0.5 * (a.lr - a.lr_min) * (1.0 + math.cos(math.pi * frac))

    def weighted_bce(z, y, cell):
        w = torch.where(y >= 0.5, w1_t[cell], w0_t[cell])
        return bce(z.float(), y) * w

    def autocast():
        return torch.autocast(device_type="cuda", dtype=amp) if amp is not None else nullcontext()

    def run(loader, training: bool, max_batches: int) -> dict:
        model.train(training)
        tot = torch.zeros(n_cells, dtype=torch.float64); cnt = torch.zeros(n_cells, dtype=torch.float64)
        tp = torch.zeros(n_cells, dtype=torch.float64); tn = torch.zeros_like(tp)
        npos = torch.zeros_like(tp); nneg = torch.zeros_like(tp)
        nb, t0 = 0, time.time()
        with torch.enable_grad() if training else torch.no_grad():
            for batch in loader:
                x = batch["syndromes"].to(device, non_blocking=pin)
                y = batch["y_correct"].to(device, non_blocking=pin)
                cell = batch["cell"].to(device, non_blocking=pin)
                p = cell_p[cell]
                if a.channels_last:
                    x = x.contiguous(memory_format=torch.channels_last_3d)
                with autocast():
                    z = model(x, p)["confidence_logit"]
                    per = weighted_bce(z, y, cell)
                    loss = per.mean()
                if training:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
                    opt.step()
                with torch.no_grad():
                    zc = z.detach().float(); pred = (zc >= 0).float()
                    c = cell.cpu()
                    tot.index_add_(0, c, per.detach().double().cpu()); cnt.index_add_(0, c, torch.ones(len(y), dtype=torch.float64))
                    tp.index_add_(0, c, (pred * y).double().cpu()); tn.index_add_(0, c, ((1 - pred) * (1 - y)).double().cpu())
                    npos.index_add_(0, c, y.double().cpu()); nneg.index_add_(0, c, (1 - y).double().cpu())
                nb += 1
                if training and nb % 200 == 0:
                    el = time.time() - t0
                    print(f"[film]   step {nb} loss={float(tot.sum() / cnt.sum()):.5f} {nb / el:.2f} it/s "
                          f"({nb * loader.dataset.batch_size / el:.0f} shots/s)", flush=True)
                if max_batches and nb >= max_batches:
                    break
        if cnt.sum() == 0:
            raise RuntimeError("no samples were read")
        per_cell = {f"{p:g}": dict(loss=float(tot[i] / max(cnt[i], 1)),
                                   bal_acc=float(0.5 * (tp[i] / max(npos[i], 1) + tn[i] / max(nneg[i], 1))),
                                   n=int(cnt[i])) for i, p in enumerate(train_cells)}
        return dict(loss=float(tot.sum() / cnt.sum()), batches=nb, samples=int(cnt.sum()),
                    seconds=time.time() - t0, per_cell=per_cell)

    def save(path: Path, extra: dict) -> None:
        torch.save(dict(model_state_dict=raw.state_dict(), uncompiled_model_state_dict=raw.state_dict(),
                        model_config=asdict(config),
                        train_args=dict({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
                                        drop_final_layer=True, drop_initial_layer=True, pf_bulk=False,
                                        balanced_bce=True, class_weights={f"{p:g}": list(w) for p, w in weights.items()},
                                        init_ckpt=str(a.init_ckpt) if a.init_ckpt else None),
                        **extra), path)

    for epoch in range(start_epoch, a.epochs + 1):
        lr_now = lr_at(epoch)
        for g in opt.param_groups:
            g["lr"] = lr_now
        print(f"[film] epoch={epoch} lr={lr_now:.3e}", flush=True)
        train_loader.dataset.set_epoch(epoch)
        tr = run(train_loader, True, a.max_steps)
        msg = f"[film] epoch={epoch} train_loss={tr['loss']:.6g} ({tr['samples']:,} shots, {tr['seconds'] / 3600:.2f} h)"
        va = None
        if val_loader is not None:
            val_loader.dataset.set_epoch(epoch)
            va = run(val_loader, False, a.val_max_batches)
            msg += f" val_loss={va['loss']:.6g}"
            msg += " | val per cell " + " ".join(f"p={k}:{v['loss']:.4f}/{v['bal_acc']:.4f}" for k, v in va["per_cell"].items())
        ze = empty_logits(raw, a.d, p_train, device)
        msg += " | z_empty " + " ".join(f"p={p:g}:{z:+.3f}" for p, z in ze.items())
        print(msg, flush=True)
        score = va["loss"] if va is not None else tr["loss"]
        if score < best_val:
            best_val = score
            save(a.output, dict(epoch=epoch, best_loss=best_val, train_metrics=tr, val_metrics=va, z_empty=ze))
            print(f"[film] saved {a.output}", flush=True)
        save(last_path, dict(optimizer_state_dict=opt.state_dict(), epoch_completed=epoch, best_loss=best_val))

    a.output.with_suffix(".json").write_text(json.dumps(dict(best_loss=best_val, checkpoint=str(a.output),
                                                             arch=config.arch, cond=a.cond, params=n_params,
                                                             cond_params=n_cond), indent=2))
    print("[film] done", flush=True)


if __name__ == "__main__":
    main()
