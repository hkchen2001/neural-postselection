"""Train the OFFLINE logical-Bell decoder (2D record grid -> 4-class label).

The offline Bell record embeds into a 2D image with local channels
``(C, W, W)`` (see ``layout.py``); a 2D ResNet (``model.py``) emits four class
logits and is trained with cross-entropy against the discrepancy label
``label = 2*ell_z + ell_x`` in {0, 1, 2, 3}:

    softmax(class_logits) = P(class | record)     argmax = the decode

This is a genuine surface-code decoding problem: the model input is two
stabilizer-syndrome layers (the noisy measured round and the noiseless
readout-derived syndrome). Physical ``DEPOLARIZE1(p_bell)`` errors on patch B
leave local syndrome traces, and the decoder infers the most likely logical
class from them — exactly like ``logical_0_stim`` (verified: a 2D CNN beats the
class prior at p=q=0.1, where a flat MLP cannot). The logical frame ``F_in`` is a
*transversal* logical and is syndrome-invisible, so two corollaries hold: (1) the
model input is the record only (no ``input_frame``); the label
``ell = decode ^ z_ref(F_in)`` depends on the frame, so training is well-posed
only on a **single F_in sector** — ``warn_if_multiframe`` flags a mixed-frame set
(the cluster data is F_in=I only); (2) plain accuracy is dominated by the class
prior — track ``macro_accuracy`` (mean per-class recall).

The **default is plain cross-entropy** (no re-weighting): the offline decoder is
a *calibrated* classifier whose ``softmax`` confidence is the postselection
signal, and CE is a proper scoring rule that learns ``P(class | record)``
directly. The syndrome lets it predict a rare class when the evidence warrants,
despite the class-0 prior. ``--balanced-ce`` (per-batch inverse-frequency
weighting) trades that calibration for higher rare-class recall and is usually
NOT wanted for the decoder — it distorts the posterior and flattens the
confidence the postselection sweep depends on. ``--auto-resume`` rolls a
model+optimizer checkpoint every epoch for SLURM wall-time-kill survival.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data import build_dataloader, default_num_workers, expand_paths, read_metadata  # type: ignore
    from model import ModelConfig, build_model  # type: ignore
else:
    from .data import build_dataloader, default_num_workers, expand_paths, read_metadata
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


def run_epoch(
    *,
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    num_classes: int,
    balanced_ce: bool,
    amp: torch.dtype | None,
    channels_last: bool,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_confidence = 0.0
    total_samples = 0
    total_batches = 0
    # Per-class confusion is the informative signal here: at p=q=0.1 class 0
    # (no discrepancy) dominates, so plain accuracy ~ the class-0 rate. Track
    # per-class hit/total so we can report macro-accuracy (mean per-class recall).
    per_class_total = torch.zeros(num_classes, dtype=torch.float64)
    per_class_correct = torch.zeros(num_classes, dtype=torch.float64)

    context = torch.enable_grad() if training else torch.no_grad()
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=training and amp == torch.float16 and device.type == "cuda",
    )

    non_blocking = device.type == "cuda"
    with context:
        for batch in loader:
            x = batch["inputs"].to(device=device, non_blocking=non_blocking)
            y = batch["y"].to(device=device, non_blocking=non_blocking).long()
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            autocast_context = (
                torch.autocast(device_type=device.type, dtype=amp)
                if amp is not None and device.type in {"cuda", "cpu"}
                else nullcontext()
            )
            with autocast_context:
                out = model(x)
                logits = out["class_logits"]
                per_sample_ce = F.cross_entropy(logits, y, reduction="none")
                if balanced_ce:
                    counts = torch.bincount(y, minlength=num_classes).clamp(min=1)
                    class_weight = y.numel() / (num_classes * counts.float())
                    sample_weight = class_weight[y]
                    loss = torch.mean(per_sample_ce * sample_weight)
                else:
                    loss = torch.mean(per_sample_ce)

            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

            n = int(y.numel())
            with torch.no_grad():
                pred = logits.detach().argmax(dim=1)
                probs = torch.softmax(logits.detach().float(), dim=1)
                total_confidence += float(probs.max(dim=1).values.sum().item())
                yc = y.detach().to("cpu")
                hit = yc[pred.to("cpu").eq(yc)]
                per_class_total += torch.bincount(yc, minlength=num_classes).double()
                per_class_correct += torch.bincount(hit, minlength=num_classes).double()
            total_loss += float(loss.item()) * n
            total_samples += n
            total_batches += 1

    if total_samples == 0:
        raise RuntimeError("no samples were read")
    present = per_class_total > 0
    recall = per_class_correct / per_class_total.clamp(min=1)
    macro = float(recall[present].mean().item()) if bool(present.any()) else float("nan")
    overall_acc = float(per_class_correct.sum().item() / total_samples)
    return {
        "loss": total_loss / total_samples,
        "accuracy": overall_acc,
        "error": 1.0 - overall_acc,
        "macro_accuracy": macro,
        "per_class_recall": [float(r) for r in recall.tolist()],
        "per_class_total": [int(t) for t in per_class_total.tolist()],
        "mean_confidence": total_confidence / total_samples,
        "samples": float(total_samples),
        "batches": float(total_batches),
    }


def warn_if_multiframe(paths: list[Path]) -> None:
    """Warn if the dataset mixes input frames (F_in sectors).

    The model input is the measurement record only (no ``input_frame``), but the
    label depends on the frame: ``ell_z = readout_parity ^ z_ref(F_in)`` (and
    likewise ell_x). So a dataset that mixes frames is NOT learnable from the
    record alone — accuracy caps near the class marginal. Train per-frame (the
    cluster data is F_in=I only), or add the frame as a model input.
    """
    counts = [0, 0, 0, 0]
    for p in paths[: min(8, len(paths))]:
        fc = read_metadata(p).get("frame_counts")
        if fc:
            counts = [a + b for a, b in zip(counts, fc)]
    nonzero = [i for i, c in enumerate(counts) if c > 0]
    if len(nonzero) > 1:
        names = ["I", "X", "Y", "Z"]
        print(
            "WARNING: training data mixes input frames "
            f"({{ {', '.join(f'{names[i]}:{counts[i]}' for i in nonzero)} }}). "
            "The model sees the measurement record only (no input_frame), but the "
            "label depends on the frame (ell = readout_parity ^ frame_ref), so a "
            "multi-frame set is NOT learnable from the record alone — accuracy will "
            "cap near the marginal. Train per-frame, or add input_frame as a model "
            "input.",
            flush=True,
        )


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
    parser = argparse.ArgumentParser(
        description="Train the offline logical-Bell decoder (2D record grid -> 4-class label).",
    )
    parser.add_argument("data", nargs="+", help="input .npz files or glob patterns")
    parser.add_argument("--val-data", nargs="*", default=None)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("logical_bell_stim/offline/checkpoints/bell_offline.pt"),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--epoch-num-chunks",
        type=int,
        default=1,
        help=(
            "split the training files into N interleaved chunks; epoch k trains "
            "on chunk (k-1) mod N only. With --auto-resume, wall-time-limited "
            "jobs cover the full dataset across successive epochs/resubmissions. "
            "N=1 keeps the normal full-dataset epoch."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--bottleneck-ratio", type=int, default=4)
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--head-hidden-layers",
        type=int,
        default=1,
        help="number of Linear+SiLU hidden blocks in the classifier head (default 1 = original head)",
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
        help="add LayerNorm in each head hidden block (stronger, more stable head)",
    )
    parser.add_argument(
        "--balanced-ce",
        action="store_true",
        help=(
            "re-weight cross-entropy by inverse class frequency within each "
            "batch. OFF by default: plain CE keeps the decoder's softmax "
            "calibrated (needed for the postselection sweep). Enable only if you "
            "want to trade calibration for rare-class recall."
        ),
    )
    parser.add_argument("--target-key", default="label")
    parser.add_argument(
        "--input-repr",
        choices=("bell4", "even2", "even1ro"),
        default="bell4",
        help=(
            "input tensor built by the dataloader. 'bell4' = 4 channels on the "
            "(2d+1) grid (measured joint X/Z + native-basis readouts). 'even2' = 2 "
            "channels (measured, readout) on the compact (d+1) even-coordinate grid, "
            "X and Z combined at their natural check positions (lossless, denser). "
            "'even1ro' = even2's readout channel alone (1 ch, measured layer dropped)."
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
            "exists, restore model+optimizer state and continue from the next "
            "epoch; otherwise start from scratch. Useful for SLURM resubmits."
        ),
    )
    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.epoch_num_chunks < 1:
        raise ValueError("--epoch-num-chunks must be >= 1")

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

    print(
        f"device={device} cuda_available={torch.cuda.is_available()} "
        f"cuda_device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a'} "
        f"amp={amp} compile={args.compile} channels_last={args.channels_last} "
        f"num_classes={args.num_classes} balanced_ce={args.balanced_ce} "
        f"num_workers={num_workers} pin_memory={pin_memory} "
        f"train_files={len(train_paths)} val_files={len(val_paths)}",
        flush=True,
    )

    in_channels = {"even2": 2, "even1ro": 1}.get(args.input_repr, 4)
    config = ModelConfig(
        # channels built by the dataloader (see data._materialize_batch):
        # bell4 -> 4 on the (2d+1) grid; even2 -> 2 (even1ro -> 1, readout only)
        # on the compact (d+1) grid.
        in_channels=in_channels,
        num_classes=args.num_classes,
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
        return build_dataloader(
            paths,
            batch_size=args.batch_size,
            shuffle_files=True,
            shuffle_samples=True,
            seed=args.seed,
            num_workers=num_workers,
            pin_memory=pin_memory,
            target_key=args.target_key,
            prefetch_factor=args.prefetch_factor,
            input_repr=args.input_repr,
        )

    train_loader = None
    if args.epoch_num_chunks == 1:
        train_loader = make_train_loader(train_paths)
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
            input_repr=args.input_repr,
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
            num_classes=args.num_classes,
            balanced_ce=args.balanced_ce,
            amp=amp,
            channels_last=args.channels_last,
        )
        message = (
            f"epoch={epoch} train_loss={train['loss']:.6g} "
            f"train_acc={train['accuracy']:.4f} train_macro={train['macro_accuracy']:.4f} "
            f"train_conf={train['mean_confidence']:.4g}"
        )
        val = None
        if val_loader is not None:
            val_loader.dataset.set_epoch(epoch)
            val = run_epoch(
                model=model,
                loader=val_loader,
                device=device,
                optimizer=None,
                num_classes=args.num_classes,
                balanced_ce=args.balanced_ce,
                amp=amp,
                channels_last=args.channels_last,
            )
            message += (
                f" val_loss={val['loss']:.6g} val_acc={val['accuracy']:.4f} "
                f"val_macro={val['macro_accuracy']:.4f} val_conf={val['mean_confidence']:.4g} "
                f"val_recall={['%.3f' % r for r in val['per_class_recall']]} "
                f"val_class_n={val['per_class_total']}"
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
