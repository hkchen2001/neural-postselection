"""Train the CNN / CNN+temporal-attention postselection classifier.

One script, one `--arch` flag, so the ablation

    pure 3D CNN            (--arch cnn)
    same backbone + 1 temporal-attention block   (--arch cnn_attn)

differs in exactly one thing. Everything else -- data loader, layer dropping,
BCEWithLogits objective (`--balanced-bce` included), optimiser, epoch loop,
checkpointing and auto-resume -- is the project's existing code, imported from
`neural_postselection/{train,data}.py` rather than reimplemented. In particular
`run_epoch` is byte-identical to the one the 20260805/20260808 gates trained
with, so results are comparable to that family.

Objective: L = BCEWithLogitsLoss(s, y), s = model(x)["confidence_logit"].
No auxiliary losses.
"""
from __future__ import annotations

import argparse
import math
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
NP_DIR = HERE.parent / "logical_0_preparation" / "neural_postselection"
for p in (str(HERE), str(NP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from data import build_dataloader, default_num_workers, expand_paths  # noqa: E402
from model_attn import AttnModelConfig, build_model  # noqa: E402
from model_st import STConfig  # noqa: E402
from model_st import build_model as build_st  # noqa: E402
from train import amp_dtype, choose_device, run_epoch, split_train_val  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", nargs="+", help="input .npz files or glob patterns")
    ap.add_argument("--val-data", nargs="*", default=None)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--output", type=Path, required=True)

    ap.add_argument("--arch", choices=("cnn", "cnn_attn", "st_attn", "st_cnn"),
                    default="cnn_attn",
                    help="cnn/cnn_attn: the small models in model_attn.py. "
                         "st_attn: CNN + full coarse-spacetime attention (model C). "
                         "st_cnn: the parameter-matched pure-CNN control for it.")
    ap.add_argument("--hidden-channels", type=int, default=128)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--bottleneck-ratio", type=int, default=4)
    ap.add_argument("--kernel-size", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--spatial-stride-stages", type=int, default=0,
                    help="number of (1,2,2) downsampling stages; 0 keeps full "
                         "spatial resolution (right choice at these lattice sizes)")
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--ffn-ratio", type=int, default=2)
    ap.add_argument("--head-hidden", type=int, default=128)
    # model C (st_attn / st_cnn) only
    ap.add_argument("--stage-widths", default="64,96,128")
    ap.add_argument("--blocks-per-stage", default="2,2,3")
    ap.add_argument("--downsample-stages", default="1")
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--ffn-dim", type=int, default=512)

    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    # LR schedule (added 2026-09-15; default const = behaviour unchanged).  cosine:
    # per-epoch cosine from --lr at epoch --lr-decay-start down to --lr-min at
    # --epochs; epochs before --lr-decay-start run at --lr.  Resume-safe: the lr
    # is set from the epoch index, not from the optimizer state.
    ap.add_argument("--lr-schedule", default="const", choices=("const", "cosine"))
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--lr-decay-start", type=int, default=1)
    ap.add_argument("--balanced-bce", action="store_true")
    ap.add_argument("--failure-weight", type=float, default=1.0)
    ap.add_argument("--target-key", default="y_correct")
    ap.add_argument("--seed", type=int, default=1)

    ap.add_argument("--drop-final-layer", action="store_true")
    ap.add_argument("--drop-initial-layer", action="store_true")
    ap.add_argument("--pf-bulk", action="store_true")

    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", default="off", choices=("off", "bf16", "fp16"))
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--prefetch-factor", type=int, default=2)
    ap.add_argument("--auto-resume", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")

    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    amp = amp_dtype(device, args.amp)

    paths = expand_paths(args.data)
    if args.val_data:
        train_paths, val_paths = paths, expand_paths(args.val_data)
    else:
        train_paths, val_paths = split_train_val(paths, args.val_fraction)

    num_workers = args.num_workers if args.num_workers is not None else default_num_workers()
    pin_memory = device.type == "cuda"

    def _ints(text):
        return tuple(int(v) for v in str(text).split(",") if str(v).strip() != "")

    if args.arch in ("st_attn", "st_cnn"):
        config = STConfig(
            arch=args.arch,
            stage_widths=_ints(args.stage_widths),
            blocks_per_stage=_ints(args.blocks_per_stage),
            downsample_stages=_ints(args.downsample_stages),
            d_model=args.d_model,
            n_heads=args.n_heads,
            ffn_dim=args.ffn_dim,
            head_hidden=args.head_hidden,
            dropout=args.dropout,
            kernel_size=args.kernel_size,
        )
        raw_model = build_st(config).to(device)
    else:
        config = AttnModelConfig(
            arch=args.arch,
            hidden_channels=args.hidden_channels,
            depth=args.depth,
            bottleneck_ratio=args.bottleneck_ratio,
            kernel_size=args.kernel_size,
            dropout=args.dropout,
            spatial_stride_stages=args.spatial_stride_stages,
            n_heads=args.n_heads,
            ffn_ratio=args.ffn_ratio,
            head_hidden=args.head_hidden,
        )
        raw_model = build_model(config).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    if args.channels_last:
        raw_model = raw_model.to(memory_format=torch.channels_last_3d)
    model = torch.compile(raw_model) if args.compile else raw_model
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    print(
        f"arch={args.arch} params={n_params:,} hidden={args.hidden_channels} "
        f"depth={args.depth} heads={args.n_heads} ffn_ratio={args.ffn_ratio} "
        f"spatial_stride_stages={args.spatial_stride_stages} "
        f"device={device} amp={amp} compile={args.compile} "
        f"channels_last={args.channels_last} num_workers={num_workers} "
        f"drop_final_layer={args.drop_final_layer} "
        f"drop_initial_layer={args.drop_initial_layer} pf_bulk={args.pf_bulk} "
        f"target={args.target_key} balanced_bce={args.balanced_bce} "
        f"train_files={len(train_paths)} val_files={len(val_paths)}",
        flush=True,
    )

    loader_kwargs = dict(
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
        target_key=args.target_key,
        prefetch_factor=args.prefetch_factor,
        drop_final_layer=args.drop_final_layer,
        pf_bulk=args.pf_bulk,
        drop_initial_layer=args.drop_initial_layer,
    )
    train_loader = build_dataloader(train_paths, shuffle_files=True,
                                    shuffle_samples=True, **loader_kwargs)
    val_loader = (
        build_dataloader(val_paths, shuffle_files=False, shuffle_samples=False,
                         **loader_kwargs)
        if val_paths else None
    )

    best_val = float("inf")
    start_epoch = 1
    last_path = args.output.with_name(args.output.stem + ".last" + args.output.suffix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.auto_resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        if ckpt["model_config"].get("arch") != args.arch:
            raise SystemExit(
                f"{last_path} was trained with arch={ckpt['model_config'].get('arch')}, "
                f"refusing to resume it as arch={args.arch}"
            )
        raw_model.load_state_dict(ckpt["uncompiled_model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch_completed"]) + 1
        best_val = float(ckpt["best_loss"])
        print(f"auto-resume: loaded {last_path} "
              f"(completed_epoch={ckpt['epoch_completed']} best_loss={best_val:.6g}); "
              f"continuing from epoch={start_epoch}", flush=True)
        if start_epoch > args.epochs:
            print(f"already trained {ckpt['epoch_completed']} epochs "
                  f"(>= --epochs={args.epochs}); nothing to do", flush=True)
            return
    elif args.auto_resume:
        print(f"auto-resume: no rolling checkpoint at {last_path}; starting from epoch=1",
              flush=True)

    epoch_kwargs = dict(
        device=device,
        lambda_gap=0.0,
        failure_weight=args.failure_weight,
        balanced_bce=args.balanced_bce,
        amp=amp,
        channels_last=args.channels_last,
    )
    def lr_at(epoch: int) -> float:
        if args.lr_schedule == "const" or epoch <= args.lr_decay_start:
            return args.lr
        span = max(args.epochs - args.lr_decay_start, 1)
        frac = min((epoch - args.lr_decay_start) / span, 1.0)
        return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * frac))

    for epoch in range(start_epoch, args.epochs + 1):
        lr_now = lr_at(epoch)
        for g in optimizer.param_groups:
            g["lr"] = lr_now
        print(f"epoch={epoch} lr={lr_now:.3e} (schedule={args.lr_schedule})", flush=True)
        train_loader.dataset.set_epoch(epoch)
        train = run_epoch(model=model, loader=train_loader, optimizer=optimizer,
                          **epoch_kwargs)
        message = (f"epoch={epoch} train_loss={train['loss']:.6g} "
                   f"train_acc={train['accuracy']:.4f} train_brier={train['brier']:.6g}")
        val = None
        if val_loader is not None:
            val_loader.dataset.set_epoch(epoch)
            val = run_epoch(model=model, loader=val_loader, optimizer=None,
                            **epoch_kwargs)
            message += (f" val_loss={val['loss']:.6g} val_acc={val['accuracy']:.4f} "
                        f"val_brier={val['brier']:.6g}")
        print(message, flush=True)

        score = val["loss"] if val is not None else train["loss"]
        if score < best_val:
            best_val = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "uncompiled_model_state_dict": raw_model.state_dict(),
                    "model_config": asdict(config),
                    "train_args": vars(args),
                    "epoch": epoch,
                    "best_loss": best_val,
                    "train_metrics": train,
                    "val_metrics": val,
                },
                args.output,
            )
            print(f"saved {args.output}", flush=True)

        torch.save(
            {
                "uncompiled_model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "model_config": asdict(config),
                "train_args": vars(args),
                "epoch_completed": epoch,
                "best_loss": best_val,
            },
            last_path,
        )

    args.output.with_suffix(".json").write_text(
        json.dumps({"best_loss": best_val, "checkpoint": str(args.output),
                    "arch": args.arch, "params": n_params}, indent=2)
    )


if __name__ == "__main__":
    main()
