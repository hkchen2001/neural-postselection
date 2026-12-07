"""Train the neural-postselection confidence model."""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data import build_dataloader, default_num_workers, expand_paths  # type: ignore
    from model import ModelConfig, build_model  # type: ignore
else:
    from .data import build_dataloader, default_num_workers, expand_paths
    from .model import ModelConfig, build_model


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(device: torch.device, mode: str) -> torch.dtype | None:
    if mode == "off":
        return None
    if mode == "fp16":
        return torch.float16
    if mode == "bf16":
        return torch.bfloat16
    if mode != "auto":
        raise ValueError(f"unsupported amp mode: {mode}")
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None


def binary_metrics(logits: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    probs = torch.sigmoid(logits)
    pred = probs >= 0.5
    truth = y >= 0.5
    correct = (pred == truth).float().mean().item()
    brier = torch.mean((probs - y) ** 2).item()
    positives = truth.float().mean().item()
    return {"accuracy": correct, "brier": brier, "positive_rate": positives}


def run_epoch(
    *,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    lambda_gap: float,
    failure_weight: float,
    balanced_bce: bool,
    amp: torch.dtype | None,
    channels_last: bool,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    mse = nn.MSELoss()
    total_loss = 0.0
    total_bce = 0.0
    total_gap = 0.0
    total_correct = 0.0
    total_brier = 0.0
    total_positive = 0.0
    total_samples = 0
    total_batches = 0

    context = torch.enable_grad() if training else torch.no_grad()
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=training and amp == torch.float16 and device.type == "cuda",
    )

    non_blocking = device.type == "cuda"
    with context:
        for batch in loader:
            x = batch["syndromes"].to(device=device, non_blocking=non_blocking)
            y = batch["y_correct"].to(device=device, non_blocking=non_blocking)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last_3d)
            autocast_context = (
                torch.autocast(device_type=device.type, dtype=amp)
                if amp is not None and device.type in {"cuda", "cpu"}
                else nullcontext()
            )
            with autocast_context:
                out = model(x)
                per_sample_bce = bce(out["confidence_logit"], y)
                weights = torch.ones_like(y)
                if failure_weight != 1.0:
                    weights = torch.where(y < 0.5, failure_weight, weights)
                if balanced_bce:
                    n_pos = torch.clamp(torch.sum(y >= 0.5), min=1)
                    n_neg = torch.clamp(torch.sum(y < 0.5), min=1)
                    pos_weight = y.numel() / (2.0 * n_pos)
                    neg_weight = y.numel() / (2.0 * n_neg)
                    weights = weights * torch.where(y >= 0.5, pos_weight, neg_weight)
                loss_bce = torch.mean(per_sample_bce * weights)
                loss = loss_bce
                loss_gap = torch.zeros((), device=device)
                if lambda_gap > 0:
                    if "gap_pred" not in out:
                        raise RuntimeError("lambda_gap > 0 requires --include-gap-head")
                    if "ea_gap" not in batch:
                        raise RuntimeError(
                            f"{batch.get('source')} does not contain ea_gap",
                        )
                    ea_gap = batch["ea_gap"].to(device=device, non_blocking=non_blocking)
                    loss_gap = mse(out["gap_pred"], ea_gap)
                    loss = loss + lambda_gap * loss_gap

            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

            n = int(y.numel())
            metrics = binary_metrics(out["confidence_logit"].detach(), y)
            total_loss += float(loss.item()) * n
            total_bce += float(loss_bce.item()) * n
            total_gap += float(loss_gap.item()) * n
            total_correct += metrics["accuracy"] * n
            total_brier += metrics["brier"] * n
            total_positive += metrics["positive_rate"] * n
            total_samples += n
            total_batches += 1

    if total_samples == 0:
        raise RuntimeError("no samples were read")
    return {
        "loss": total_loss / total_samples,
        "bce": total_bce / total_samples,
        "gap_mse": total_gap / total_samples,
        "accuracy": total_correct / total_samples,
        "brier": total_brier / total_samples,
        "positive_rate": total_positive / total_samples,
        "samples": float(total_samples),
        "batches": float(total_batches),
    }


def split_train_val(paths: list[Path], val_fraction: float) -> tuple[list[Path], list[Path]]:
    if val_fraction <= 0:
        return paths, []
    if not 0 < val_fraction < 1:
        raise ValueError("--val-fraction must be in [0, 1)")
    n_val = max(1, int(math.ceil(len(paths) * val_fraction)))
    if n_val >= len(paths):
        raise ValueError("validation split would leave no training files")
    return paths[:-n_val], paths[-n_val:]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train neural postselection CNN.")
    parser.add_argument("data", nargs="+", help="input .npz files or glob patterns")
    parser.add_argument("--val-data", nargs="*", default=None)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("neural_postselection/checkpoints/model.pt"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--bottleneck-ratio", type=int, default=4)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--include-gap-head", action="store_true")
    parser.add_argument("--lambda-gap", type=float, default=0.0)
    parser.add_argument(
        "--failure-weight",
        type=float,
        default=1.0,
        help="multiply BCE loss for y_correct=0 samples",
    )
    parser.add_argument(
        "--balanced-bce",
        action="store_true",
        help="rebalance positive/negative BCE terms within each batch",
    )
    parser.add_argument("--target-key", default="y_correct")
    parser.add_argument(
        "--drop-final-layer",
        action="store_true",
        help="withhold the final detector layer from the input tensor "
        "(input becomes the R syndrome-round layers only)",
    )
    parser.add_argument(
        "--pf-bulk",
        action="store_true",
        help="input = first R layers of the PERFECT-FINAL record, derived "
        "from the stored real record (final layer XORed into layer R, then "
        "dropped); overrides --drop-final-layer",
    )
    parser.add_argument(
        "--drop-initial-layer",
        action="store_true",
        help="withhold the first detector layer (time-1 round) from the "
        "input tensor; composes with --drop-final-layer (bulk layers only)",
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
        help="wrap the model with torch.compile; useful on A100, not needed for smoke tests",
    )
    parser.add_argument(
        "--channels-last",
        action="store_true",
        help="use channels_last_3d memory format for 3D convolutions",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help=(
            "DataLoader worker count. Defaults to $SLURM_CPUS_PER_TASK when set, "
            "else 0. On Della match this to --cpus-per-task."
        ),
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
            "exists, restore model+optimizer state and continue training from "
            "the next epoch; otherwise start from scratch. Useful for SLURM "
            "wall-time-kill resubmits."
        ),
    )
    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")

    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    amp = amp_dtype(device, args.amp)
    paths = expand_paths(args.data)
    if args.val_data:
        train_paths = paths
        val_paths = expand_paths(args.val_data)
    else:
        train_paths, val_paths = split_train_val(paths, args.val_fraction)

    num_workers = (
        args.num_workers if args.num_workers is not None else default_num_workers()
    )
    pin_memory = device.type == "cuda"

    print(
        f"device={device} cuda_available={torch.cuda.is_available()} "
        f"cuda_device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a'} "
        f"amp={amp} compile={args.compile} channels_last={args.channels_last} "
        f"num_workers={num_workers} pin_memory={pin_memory} "
        f"drop_final_layer={args.drop_final_layer} pf_bulk={args.pf_bulk} "
        f"drop_initial_layer={args.drop_initial_layer} "
        f"train_files={len(train_paths)} val_files={len(val_paths)}",
        flush=True,
    )

    config = ModelConfig(
        hidden_channels=args.hidden_channels,
        depth=args.depth,
        bottleneck_ratio=args.bottleneck_ratio,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
        include_gap_head=args.include_gap_head,
    )
    raw_model = build_model(config).to(device)
    if args.channels_last:
        raw_model = raw_model.to(memory_format=torch.channels_last_3d)
    model = torch.compile(raw_model) if args.compile else raw_model
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    train_loader = build_dataloader(
        train_paths,
        batch_size=args.batch_size,
        shuffle_files=True,
        shuffle_samples=True,
        seed=args.seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
        target_key=args.target_key,
        prefetch_factor=args.prefetch_factor,
        drop_final_layer=args.drop_final_layer,
        pf_bulk=args.pf_bulk,
        drop_initial_layer=args.drop_initial_layer,
    )
    val_loader = None
    if val_paths:
        val_loader = build_dataloader(
            val_paths,
            batch_size=args.batch_size,
            shuffle_files=False,
            shuffle_samples=False,
            seed=args.seed,
            num_workers=num_workers,
            pin_memory=pin_memory,
            target_key=args.target_key,
            prefetch_factor=args.prefetch_factor,
            drop_final_layer=args.drop_final_layer,
            pf_bulk=args.pf_bulk,
            drop_initial_layer=args.drop_initial_layer,
        )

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
        train_loader.dataset.set_epoch(epoch)
        train = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
            lambda_gap=args.lambda_gap,
            failure_weight=args.failure_weight,
            balanced_bce=args.balanced_bce,
            amp=amp,
            channels_last=args.channels_last,
        )
        message = (
            f"epoch={epoch} train_loss={train['loss']:.6g} "
            f"train_acc={train['accuracy']:.4f} train_brier={train['brier']:.6g}"
        )
        val = None
        if val_loader is not None:
            val_loader.dataset.set_epoch(epoch)
            val = run_epoch(
                model=model,
                loader=val_loader,
                device=device,
                optimizer=None,
                lambda_gap=args.lambda_gap,
                failure_weight=args.failure_weight,
                balanced_bce=args.balanced_bce,
                amp=amp,
                channels_last=args.channels_last,
            )
            message += (
                f" val_loss={val['loss']:.6g} val_acc={val['accuracy']:.4f} "
                f"val_brier={val['brier']:.6g}"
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

    metrics_path = args.output.with_suffix(".json")
    metrics_path.write_text(
        json.dumps({"best_loss": best_val, "checkpoint": str(args.output)}, indent=2),
    )


if __name__ == "__main__":
    main()
