"""Train the ONLINE logical-Bell confidence estimator (measured layer -> BCE).

Stage 3 of the two-stage pipeline. The model input is the layer-0 **measured**
syndrome only, in the dense compact even-grid format the offline ``even2``
classifier uses (= even2 channel 0; the readout layer is withheld -- see
``online/data.py``). A 2D ResNet (``online/model.py``, same backbone blocks as
the offline decoder) emits a single logit trained with **BCE** against
``offline_agree`` (written by ``generate_online_data.py``):

    sigmoid(confidence_logit) = P(offline classifier correct | measured syndrome)

This makes the net a **verifier / postselection gate**, not a logical decoder:
it emits no class, only the probability that -- once the readout arrives and the
offline classifier runs -- that classifier will be right. Threshold the score to
accept/abort shots in real time.

The **default is plain BCE** (no re-weighting): BCE is a proper scoring rule, so
the sigmoid stays calibrated -- which IS the postselection signal, the same
argument as plain CE for the offline decoder. The agree class dominates
(~0.93..0.98 for d=5..11 at p=q=0.1), so track ``recall_wrong`` (how often
misdecoded shots are flagged) alongside plain accuracy; ``--balanced-bce``
(per-batch inverse-frequency weighting, tempered by ``--balanced-bce-alpha``:
weight = (N / (2 * count)) ** alpha, so alpha=0 is plain BCE, alpha=0.5
square-root reweighting, alpha=1 full balancing) trades calibration for
wrong-class recall and is usually NOT wanted. ``--auto-resume`` rolls a
model+optimizer checkpoint every epoch for SLURM wall-time-kill survival.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline.train import (  # noqa: E402  (shared CLI/loop helpers)
    amp_dtype,
    choose_device,
    split_train_val,
    warn_if_multiframe,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data import build_online_dataloader, default_num_workers, expand_paths  # type: ignore
    from model import OnlineModelConfig, build_model  # type: ignore
else:
    from .data import build_online_dataloader, default_num_workers, expand_paths
    from .model import OnlineModelConfig, build_model


def run_epoch(
    *,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    balanced_bce: bool,
    balanced_bce_alpha: float,
    amp: torch.dtype | None,
    channels_last: bool,
    weight_log_batches: int = 0,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_prob = 0.0
    total_samples = 0
    total_batches = 0
    # agree=1 dominates, so plain accuracy ~ the agree rate. Track per-class
    # hits so recall_wrong (flagging misdecoded shots) is visible.
    per_class_total = torch.zeros(2, dtype=torch.float64)
    per_class_correct = torch.zeros(2, dtype=torch.float64)

    context = torch.enable_grad() if training else torch.no_grad()
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=training and amp == torch.float16 and device.type == "cuda",
    )

    non_blocking = device.type == "cuda"
    with context:
        for batch in loader:
            x = batch["inputs"].to(device=device, non_blocking=non_blocking)
            y = batch["y"].to(device=device, non_blocking=non_blocking).float()
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            autocast_context = (
                torch.autocast(device_type=device.type, dtype=amp)
                if amp is not None and device.type in {"cuda", "cpu"}
                else nullcontext()
            )
            with autocast_context:
                out = model(x)
                logit = out["confidence_logit"]
                per_sample = F.binary_cross_entropy_with_logits(
                    logit.float(), y, reduction="none",
                )
                if balanced_bce:
                    counts = torch.bincount(y.long(), minlength=2).clamp(min=1)
                    # Tempered inverse-frequency: alpha=0 plain BCE, alpha=1
                    # full per-batch balancing (the pre-alpha behavior).
                    class_weight = (
                        y.numel() / (2 * counts.float())
                    ) ** balanced_bce_alpha
                    loss = torch.mean(per_sample * class_weight[y.long()])
                    if total_batches < weight_log_batches:
                        print(
                            f"balanced_bce batch={total_batches + 1} "
                            f"alpha={balanced_bce_alpha:g} n={y.numel()} "
                            f"counts(wrong,agree)={counts.tolist()} "
                            f"weight_wrong={float(class_weight[0]):.6g} "
                            f"weight_agree={float(class_weight[1]):.6g}",
                            flush=True,
                        )
                else:
                    loss = torch.mean(per_sample)

            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

            n = int(y.numel())
            with torch.no_grad():
                prob = torch.sigmoid(logit.detach().float())
                total_prob += float(prob.sum().item())
                pred = (prob > 0.5).long().to("cpu")
                yc = y.detach().long().to("cpu")
                hit = yc[pred.eq(yc)]
                per_class_total += torch.bincount(yc, minlength=2).double()
                per_class_correct += torch.bincount(hit, minlength=2).double()
            total_loss += float(loss.item()) * n
            total_samples += n
            total_batches += 1

    if total_samples == 0:
        raise RuntimeError("no samples were read")
    recall = per_class_correct / per_class_total.clamp(min=1)
    overall_acc = float(per_class_correct.sum().item() / total_samples)
    agree_rate = float(per_class_total[1].item() / total_samples)
    return {
        "loss": total_loss / total_samples,
        "accuracy": overall_acc,
        # recall_wrong: fraction of misdecoded shots (agree=0) the gate flags;
        # recall_agree: fraction of correct shots it accepts (at threshold 0.5).
        "recall_wrong": float(recall[0]),
        "recall_agree": float(recall[1]),
        "class_totals": [int(t) for t in per_class_total.tolist()],
        # Calibration check: for a calibrated gate mean_prob ~= agree_rate.
        "mean_prob": total_prob / total_samples,
        "agree_rate": agree_rate,
        "samples": float(total_samples),
        "batches": float(total_batches),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train the online logical-Bell confidence estimator "
            "(measured even-grid layer -> P(offline correct), BCE)."
        ),
    )
    parser.add_argument("data", nargs="+", help="bell_online .npz files or glob patterns")
    parser.add_argument("--val-data", nargs="*", default=None)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("logical_bell_stim/online/checkpoints/bell_online.pt"),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--epoch-num-chunks",
        type=int,
        default=1,
        help=(
            "split the training files into N interleaved chunks; epoch k trains "
            "on chunk (k-1) mod N only (wall-time-friendly, see offline/train.py)"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--bottleneck-ratio", type=int, default=4)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--head-hidden-layers",
        type=int,
        default=1,
        help="number of Linear+SiLU hidden blocks in the head",
    )
    parser.add_argument(
        "--head-hidden-channels",
        type=int,
        default=0,
        help="width of the head hidden layers; 0 uses --hidden-channels",
    )
    parser.add_argument(
        "--head-norm",
        action="store_true",
        help="add LayerNorm in each head hidden block",
    )
    parser.add_argument(
        "--balanced-bce",
        action="store_true",
        help=(
            "re-weight BCE by inverse class frequency within each batch. OFF by "
            "default: plain BCE keeps the gate's sigmoid calibrated (needed for "
            "postselection thresholds). Enable only to trade calibration for "
            "wrong-class recall."
        ),
    )
    parser.add_argument(
        "--balanced-bce-alpha",
        type=float,
        default=0.5,
        help=(
            "temper the --balanced-bce weights: weight = (N / (2*count))**alpha "
            "per batch. alpha=0 recovers plain BCE, alpha=0.5 square-root "
            "inverse-frequency (default), alpha=1 full balancing (the previous "
            "--balanced-bce behavior). Ignored without --balanced-bce."
        ),
    )
    parser.add_argument(
        "--disagree-data",
        nargs="+",
        default=None,
        help=(
            "all-wrong pool files/globs (e.g. the 20260711 disagree .npz). "
            "When set, every TRAINING batch holds exactly "
            "round(--disagree-frac * batch) rows sampled with replacement from "
            "this pool and the rest from the natural stream — explicit-mixing "
            "rebalancing (data-route alternative to --balanced-bce). The val "
            "split is never mixed."
        ),
    )
    parser.add_argument(
        "--disagree-frac",
        type=float,
        default=0.5,
        help=(
            "per-batch fraction drawn from --disagree-data (default 0.5 = "
            "fully even wrong/agree batches). Ignored without --disagree-data."
        ),
    )
    parser.add_argument("--target-key", default="offline_agree")
    parser.add_argument(
        "--data-format",
        choices=("bell_online", "teleport1"),
        default="bell_online",
        help=(
            "shard format: bell_online = the 2D offline-record shards (default, "
            "unchanged behavior); teleport1 = the 20260724 teleport shards "
            "(Q1|P1 prep bits -> even1 joint parity, target mwpm_agree; "
            "set --target-key mwpm_agree)"
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--amp",
        choices=("auto", "off", "fp16", "bf16"),
        default="auto",
        help="mixed precision mode; auto uses bf16/fp16 on CUDA and fp32 elsewhere",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="wrap the model with torch.compile; useful on A100, not for smoke tests",
    )
    parser.add_argument(
        "--channels-last",
        action="store_true",
        help="use channels_last memory format for 2D convolutions",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker count; defaults to $SLURM_CPUS_PER_TASK, else 0",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help="number of batches each DataLoader worker prefetches",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--auto-resume",
        action="store_true",
        help=(
            "if a sibling rolling checkpoint <output_stem>.last<output_suffix> "
            "exists, restore model+optimizer state and continue from the next "
            "epoch; otherwise start from scratch. Useful for SLURM resubmits."
        ),
    )
    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.epoch_num_chunks < 1:
        raise ValueError("--epoch-num-chunks must be >= 1")

    if args.data_format == "teleport1":
        if args.disagree_data:
            raise ValueError("--disagree-data is not supported with --data-format teleport1")
        if __package__ in (None, ""):
            from data_teleport1 import build_teleport1_dataloader  # type: ignore
        else:
            from .data_teleport1 import build_teleport1_dataloader

    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    amp = amp_dtype(device, args.amp)
    paths = expand_paths(args.data)
    if args.val_data:
        train_paths = paths
        val_paths = expand_paths(args.val_data)
    else:
        train_paths, val_paths = split_train_val(paths, args.val_fraction)
    warn_if_multiframe(train_paths)

    num_workers = (
        args.num_workers if args.num_workers is not None else default_num_workers()
    )
    pin_memory = device.type == "cuda"

    mix_paths = expand_paths(args.disagree_data) if args.disagree_data else None
    if mix_paths is not None:
        overlap = set(mix_paths) & (set(train_paths) | set(val_paths))
        if overlap:
            raise ValueError(
                f"--disagree-data overlaps train/val files: {sorted(overlap)[:3]}"
            )

    print(
        f"device={device} cuda_available={torch.cuda.is_available()} "
        f"cuda_device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a'} "
        f"amp={amp} compile={args.compile} channels_last={args.channels_last} "
        f"balanced_bce={args.balanced_bce} "
        f"balanced_bce_alpha={args.balanced_bce_alpha:g} "
        f"disagree_files={len(mix_paths) if mix_paths else 0} "
        f"disagree_frac={args.disagree_frac if mix_paths else 0:g} "
        f"target_key={args.target_key} "
        f"num_workers={num_workers} pin_memory={pin_memory} "
        f"train_files={len(train_paths)} val_files={len(val_paths)}",
        flush=True,
    )

    config = OnlineModelConfig(
        in_channels=1,  # measured even-grid layer only (online/data.py slices even2 ch0)
        hidden_channels=args.hidden_channels,
        depth=args.depth,
        bottleneck_ratio=args.bottleneck_ratio,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
        head_hidden_layers=args.head_hidden_layers,
        head_hidden_channels=args.head_hidden_channels,
        head_norm=args.head_norm,
    )
    raw_model = build_model(config).to(device)
    if args.channels_last:
        raw_model = raw_model.to(memory_format=torch.channels_last)
    model = torch.compile(raw_model) if args.compile else raw_model
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    if args.epoch_num_chunks > len(train_paths):
        raise ValueError(
            f"--epoch-num-chunks={args.epoch_num_chunks} exceeds the "
            f"{len(train_paths)} training files"
        )

    def make_train_loader(paths: list[Path]):
        if args.data_format == "teleport1":
            return build_teleport1_dataloader(
                paths,
                batch_size=args.batch_size,
                shuffle_files=True,
                shuffle_samples=True,
                seed=args.seed,
                num_workers=num_workers,
                pin_memory=pin_memory,
                target_key=args.target_key,
                prefetch_factor=args.prefetch_factor,
            )
        return build_online_dataloader(
            paths,
            batch_size=args.batch_size,
            shuffle_files=True,
            shuffle_samples=True,
            seed=args.seed,
            num_workers=num_workers,
            pin_memory=pin_memory,
            target_key=args.target_key,
            prefetch_factor=args.prefetch_factor,
            mix_paths=mix_paths,
            mix_frac=args.disagree_frac,
        )

    def make_val_loader(paths: list[Path]):
        builder = (
            build_teleport1_dataloader
            if args.data_format == "teleport1"
            else build_online_dataloader
        )
        return builder(
            paths,
            batch_size=args.batch_size,
            shuffle_files=False,
            shuffle_samples=False,
            seed=args.seed,
            num_workers=num_workers,
            pin_memory=pin_memory,
            target_key=args.target_key,
            prefetch_factor=args.prefetch_factor,
        )

    train_loader = None
    if args.epoch_num_chunks == 1:
        train_loader = make_train_loader(train_paths)
    val_loader = None
    if val_paths:
        val_loader = make_val_loader(val_paths)

    best_val = float("inf")
    start_epoch = 1
    last_path = args.output.with_name(args.output.stem + ".last" + args.output.suffix)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.auto_resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["uncompiled_model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch_completed"]) + 1
        best_val = float(ckpt["best_loss"])
        print(
            f"auto-resume: loaded {last_path} (completed_epoch={ckpt['epoch_completed']} "
            f"best_loss={best_val:.6g}); continuing from epoch={start_epoch}",
            flush=True,
        )
        if start_epoch > args.epochs:
            print(
                f"already trained {ckpt['epoch_completed']} epochs (>= --epochs={args.epochs}); nothing to do",
                flush=True,
            )
            return
    elif args.auto_resume:
        print(f"auto-resume: no rolling checkpoint at {last_path}; starting from epoch=1", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        if args.epoch_num_chunks > 1:
            chunk = (epoch - 1) % args.epoch_num_chunks
            epoch_paths = train_paths[chunk :: args.epoch_num_chunks]
            print(
                f"epoch={epoch} chunk={chunk + 1}/{args.epoch_num_chunks} "
                f"({len(epoch_paths)} of {len(train_paths)} train files)",
                flush=True,
            )
            train_loader = make_train_loader(epoch_paths)
        train_loader.dataset.set_epoch(epoch)
        train = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            balanced_bce=args.balanced_bce,
            balanced_bce_alpha=args.balanced_bce_alpha,
            amp=amp,
            channels_last=args.channels_last,
            # Verify the tempered weighting on the first trained epoch only.
            weight_log_batches=5 if epoch == start_epoch else 0,
        )
        message = (
            f"epoch={epoch} train_loss={train['loss']:.6g} "
            f"train_acc={train['accuracy']:.4f} "
            f"train_recall_wrong={train['recall_wrong']:.4f} "
            f"train_mean_prob={train['mean_prob']:.4g}"
        )
        val = None
        if val_loader is not None:
            val_loader.dataset.set_epoch(epoch)
            val = run_epoch(
                model=model,
                loader=val_loader,
                device=device,
                optimizer=None,
                balanced_bce=args.balanced_bce,
                balanced_bce_alpha=args.balanced_bce_alpha,
                amp=amp,
                channels_last=args.channels_last,
            )
            message += (
                f" val_loss={val['loss']:.6g} val_acc={val['accuracy']:.4f} "
                f"val_recall_wrong={val['recall_wrong']:.4f} "
                f"val_recall_agree={val['recall_agree']:.4f} "
                f"val_mean_prob={val['mean_prob']:.4g} "
                f"val_agree_rate={val['agree_rate']:.4f} "
                f"val_class_n={val['class_totals']}"
            )
        print(message, flush=True)

        score = val["loss"] if val is not None else train["loss"]
        if score < best_val:
            best_val = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "uncompiled_model_state_dict": raw_model.state_dict(),
                    "model_config": asdict(config),
                    "train_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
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
                "train_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "epoch_completed": epoch,
                "best_loss": best_val,
            },
            last_path,
        )

    metrics_path = args.output.with_suffix(".json")
    metrics_path.write_text(
        json.dumps({"best_loss": best_val, "checkpoint": str(args.output)}, indent=2),
    )


if __name__ == "__main__":
    main()
