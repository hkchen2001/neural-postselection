"""Evaluate neural-postselection confidence checkpoints."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data import build_dataloader, default_num_workers, expand_paths  # type: ignore
    from model import ModelConfig, build_model  # type: ignore
    from train import choose_device  # type: ignore
else:
    from .data import build_dataloader, default_num_workers, expand_paths
    from .model import ModelConfig, build_model
    from .train import choose_device


def load_checkpoint(path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = ModelConfig(**checkpoint["model_config"])
    model = build_model(config).to(device)
    state_dict = checkpoint.get("uncompiled_model_state_dict", checkpoint["model_state_dict"])
    model.load_state_dict(state_dict)
    model.eval()
    return model, checkpoint.get("train_args", {})


def collect_predictions(
    *,
    model: torch.nn.Module,
    paths: list[Path],
    batch_size: int,
    device: torch.device,
    target_key: str,
    num_workers: int,
    drop_final_layer: bool = False,
    pf_bulk: bool = False,
    drop_initial_layer: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    loader = build_dataloader(
        paths,
        batch_size=batch_size,
        shuffle_files=False,
        shuffle_samples=False,
        seed=0,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        target_key=target_key,
        drop_final_layer=drop_final_layer,
        pf_bulk=pf_bulk,
        drop_initial_layer=drop_initial_layer,
    )
    non_blocking = device.type == "cuda"

    logits: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    real_labels: list[np.ndarray] = []
    saw_real = False
    with torch.no_grad():
        for batch in loader:
            x = batch["syndromes"].to(device=device, non_blocking=non_blocking)
            y = batch["y_correct"]
            out = model(x)
            logits.append(out["confidence_logit"].float().cpu().numpy())
            labels.append(y.cpu().numpy())
            if "y_real_correct" in batch:
                saw_real = True
                real_labels.append(batch["y_real_correct"].cpu().numpy())

    z = np.concatenate(logits)
    y = np.concatenate(labels).astype(np.uint8)
    y_real = np.concatenate(real_labels).astype(np.uint8) if saw_real else None
    return z, y, y_real


def tail_rows(
    logits: np.ndarray,
    y_correct: np.ndarray,
    *,
    n_points: int,
    min_acceptance: float,
) -> list[dict[str, float]]:
    """Acceptance-targeted deep cuts: rank by raw logit (no sigmoid saturation),
    take the top-k most-confident shots at log-spaced acceptance targets."""
    order = np.argsort(-logits, kind="stable")
    y_sorted = y_correct[order].astype(np.float64)
    err_cum = np.cumsum(1.0 - y_sorted)
    n = len(logits)
    rows: list[dict[str, float]] = []
    for target in np.geomspace(1.0, min_acceptance, n_points):
        k = max(1, int(round(target * n)))
        rows.append(
            {
                "target_acceptance": float(target),
                "acceptance_rate": k / n,
                "accepted": float(k),
                "logit_cutoff": float(logits[order[k - 1]]),
                "perfect_final_error_rate": float(err_cum[k - 1] / k),
                "errors_accepted": float(err_cum[k - 1]),
            },
        )
    return rows


def threshold_rows(
    probs: np.ndarray,
    y_correct: np.ndarray,
    y_real_correct: np.ndarray | None,
    thresholds: np.ndarray,
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for threshold in thresholds:
        accepted = probs >= threshold
        n_accept = int(accepted.sum())
        acceptance = n_accept / len(probs)
        if n_accept == 0:
            perfect_final_error = float("nan")
            noisy_final_error = float("nan")
        else:
            perfect_final_error = 1.0 - float(y_correct[accepted].mean())
            noisy_final_error = (
                1.0 - float(y_real_correct[accepted].mean())
                if y_real_correct is not None
                else float("nan")
            )
        rows.append(
            {
                "threshold": float(threshold),
                "acceptance_rate": acceptance,
                "accepted": float(n_accept),
                "perfect_final_error_rate": perfect_final_error,
                "noisy_final_error_rate": noisy_final_error,
            },
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate confidence checkpoint.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", nargs="+", help="input .npz files or glob patterns")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--target-key", default="y_correct")
    parser.add_argument("--num-thresholds", type=int, default=101)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument(
        "--tail-csv",
        type=Path,
        default=None,
        help="also write logit-ranked top-k cuts at log-spaced acceptance targets",
    )
    parser.add_argument("--tail-points", type=int, default=200)
    parser.add_argument("--tail-min-acceptance", type=float, default=1e-4)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader worker count; defaults to $SLURM_CPUS_PER_TASK else 0.",
    )
    args = parser.parse_args()

    device = choose_device(args.device)
    paths = expand_paths(args.data)
    num_workers = (
        args.num_workers if args.num_workers is not None else default_num_workers()
    )
    print(
        f"device={device} cuda_available={torch.cuda.is_available()} "
        f"num_workers={num_workers} files={len(paths)}",
        flush=True,
    )
    model, train_args = load_checkpoint(args.checkpoint, device)
    drop_final_layer = bool(train_args.get("drop_final_layer", False))
    pf_bulk = bool(train_args.get("pf_bulk", False))
    drop_initial_layer = bool(train_args.get("drop_initial_layer", False))
    print(
        f"checkpoint train_args: drop_final_layer={drop_final_layer} pf_bulk={pf_bulk} "
        f"drop_initial_layer={drop_initial_layer} "
        "(eval loader matches)",
        flush=True,
    )
    logits, y_correct, y_real_correct = collect_predictions(
        model=model,
        paths=paths,
        batch_size=args.batch_size,
        device=device,
        target_key=args.target_key,
        num_workers=num_workers,
        drop_final_layer=drop_final_layer,
        pf_bulk=pf_bulk,
        drop_initial_layer=drop_initial_layer,
    )
    probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    thresholds = np.linspace(0.0, 1.0, args.num_thresholds)
    rows = threshold_rows(probs, y_correct, y_real_correct, thresholds)

    accuracy = float(((probs >= 0.5) == (y_correct >= 0.5)).mean())
    brier = float(np.mean((probs - y_correct) ** 2))
    print(f"samples={len(probs)} accuracy={accuracy:.6g} brier={brier:.6g}")
    for row in rows[:: max(1, len(rows) // 10)]:
        print(
            "threshold={threshold:.3f} acceptance={acceptance_rate:.4f} "
            "perfect_final_error={perfect_final_error_rate:.6g} "
            "noisy_final_error={noisy_final_error_rate:.6g}".format(**row),
        )

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.output_csv}")

    if args.tail_csv is not None:
        t_rows = tail_rows(
            logits,
            y_correct,
            n_points=args.tail_points,
            min_acceptance=args.tail_min_acceptance,
        )
        for row in t_rows[:: max(1, len(t_rows) // 10)]:
            print(
                "tail acceptance={acceptance_rate:.6f} "
                "error={perfect_final_error_rate:.6g} "
                "errors_accepted={errors_accepted:.0f}".format(**row),
            )
        args.tail_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.tail_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(t_rows[0]))
            writer.writeheader()
            writer.writerows(t_rows)
        print(f"wrote {args.tail_csv}")


if __name__ == "__main__":
    main()
