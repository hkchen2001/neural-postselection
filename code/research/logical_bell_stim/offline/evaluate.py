"""Evaluate the offline logical-Bell decoder: accuracy, confusion, postselection.

For each shot the 2D ResNet emits four class logits; ``softmax`` gives the class
posterior, ``argmax`` the decode, and ``max(softmax)`` the decode confidence. We
report:

* overall and per-class accuracy and the 4x4 confusion matrix;
* a **postselection sweep**: keep shots whose confidence ``max(softmax) >= tau``
  and report the logical error rate (decode != label) among the kept shots vs the
  acceptance rate. ``tau`` at the minimum (1/num_classes) keeps everything and is
  the unconditional logical error rate.
"""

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


def load_checkpoint(path: Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = ModelConfig(**checkpoint["model_config"])
    model = build_model(config).to(device)
    state_dict = checkpoint.get("uncompiled_model_state_dict", checkpoint["model_state_dict"])
    model.load_state_dict(state_dict)
    model.eval()
    return model


def collect_probs(
    *,
    model: torch.nn.Module,
    paths: list[Path],
    batch_size: int,
    device: torch.device,
    target_key: str,
    num_workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    # Match the dataloader representation to what the checkpoint was trained on:
    # in_channels 1 -> readout-only even-grid ('even1ro'), 2 -> compact even-grid
    # ('even2'), else 4-channel Bell ('bell4').
    cfg = getattr(model, "config", None)
    in_ch = cfg.in_channels if cfg is not None else 4
    input_repr = {1: "even1ro", 2: "even2"}.get(in_ch, "bell4")
    loader = build_dataloader(
        paths,
        batch_size=batch_size,
        shuffle_files=False,
        shuffle_samples=False,
        seed=0,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        target_key=target_key,
        input_repr=input_repr,
    )
    non_blocking = device.type == "cuda"
    probs: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["inputs"].to(device=device, non_blocking=non_blocking)
            out = model(x)
            p = torch.softmax(out["class_logits"].float(), dim=1)
            probs.append(p.cpu().numpy())
            labels.append(batch["y"].cpu().numpy())
    return np.concatenate(probs), np.concatenate(labels).astype(np.int64)


def postselection_rows(
    probs: np.ndarray,
    y: np.ndarray,
    thresholds: np.ndarray,
) -> list[dict[str, float]]:
    pred = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    wrong = pred != y
    n = len(y)
    rows: list[dict[str, float]] = []
    for tau in thresholds:
        accepted = confidence >= tau
        n_accept = int(accepted.sum())
        rows.append(
            {
                "confidence_threshold": float(tau),
                "acceptance_rate": n_accept / n,
                "accepted": float(n_accept),
                "logical_error_rate": (
                    float(wrong[accepted].mean()) if n_accept else float("nan")
                ),
            },
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the offline logical-Bell decoder.")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data", nargs="+", help="input .npz files or glob patterns")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--target-key", default="label")
    parser.add_argument("--num-classes", type=int, default=4)
    parser.add_argument("--num-thresholds", type=int, default=101)
    parser.add_argument("--output-csv", type=Path, default=None)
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
    model = load_checkpoint(args.checkpoint, device)
    probs, y = collect_probs(
        model=model,
        paths=paths,
        batch_size=args.batch_size,
        device=device,
        target_key=args.target_key,
        num_workers=num_workers,
    )
    C = args.num_classes
    pred = probs.argmax(axis=1)
    accuracy = float((pred == y).mean())

    # Per-class accuracy + confusion matrix (rows = true, cols = predicted).
    confusion = np.zeros((C, C), dtype=np.int64)
    np.add.at(confusion, (y, pred), 1)
    class_counts = np.bincount(y, minlength=C)
    per_class_acc = [
        float(confusion[c, c] / class_counts[c]) if class_counts[c] else float("nan")
        for c in range(C)
    ]

    print(
        f"samples={len(y)} accuracy={accuracy:.6g} error={1.0 - accuracy:.6g}",
        flush=True,
    )
    print(f"class_counts={class_counts.tolist()}")
    print(f"per_class_accuracy={['%.5g' % a for a in per_class_acc]}")
    print("confusion (rows=true, cols=pred):")
    for c in range(C):
        print("  " + " ".join(f"{confusion[c, j]:8d}" for j in range(C)))

    thresholds = np.linspace(1.0 / C, 1.0, args.num_thresholds)
    rows = postselection_rows(probs, y, thresholds)
    for row in rows[:: max(1, len(rows) // 10)]:
        print(
            "conf>={confidence_threshold:.3f} acceptance={acceptance_rate:.4f} "
            "logical_error={logical_error_rate:.6g}".format(**row),
        )

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.output_csv}")


if __name__ == "__main__":
    main()
