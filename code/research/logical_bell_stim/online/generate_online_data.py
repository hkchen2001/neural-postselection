"""Relabel offline logical-Bell shots with the trained offline classifier.

This is the Bell analogue of ``logical_0_stim/online/generate_online_data.py``
(stage 2 of the two-stage pipeline, run after the offline classifier is trained):

    offline .npz (records + label)  --[trained offline classifier]-->
    online .npz (records + offline_pred / logits / agree + label)

For every shot it feeds the full record (measured + readout-derived syndrome
layers) through the trained offline 4-class classifier -- using the exact
dataloader reduction the checkpoint was trained with (``bell4`` / ``even2``,
inferred from the checkpoint's ``in_channels`` like ``offline/evaluate.py``) --
and writes an online file containing:

    raw_records_packed / raw_records_shape   full record, copied verbatim
    label                uint8               ground-truth 4-class label
    input_frame          uint8               sidecar, copied verbatim
    logical_discrepancy  uint8 (shots, 2)    sidecar, copied verbatim
    offline_logits       float32 (shots, 4)  classifier class logits
    offline_pred         uint8               argmax class = classifier decode
    offline_agree        bool                offline_pred == label  -> TRAINING TARGET
    metadata_json                            provenance-updated metadata

``offline_agree`` is the online training target: **True where the offline
classifier decoded the shot correctly, False where it was wrong.** A student
trained on it from a reduced input (e.g. the measured syndrome layer only)
learns P(offline-correct | student input) -- a verifier / postselection signal,
not a logical decode (same LHS/RHS argument as logical_0_stim's README). The
full record is kept on disk so the student input reduction stays a train-time
choice, exactly like ``input_repr`` already is for the offline decoder.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Make the sibling ``offline`` package importable (layout + dataloader + model).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline.data import _load_shard, _materialize_batch, expand_paths, read_metadata  # noqa: E402
from offline.model import ModelConfig, build_model  # noqa: E402


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_offline_model(path: Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = ModelConfig(**checkpoint["model_config"])
    model = build_model(config).to(device)
    state_dict = checkpoint.get("uncompiled_model_state_dict", checkpoint["model_state_dict"])
    model.load_state_dict(state_dict)
    model.eval()
    return model


def infer_input_repr(model: torch.nn.Module) -> str:
    """Match ``offline/evaluate.py``: in_channels 1 -> even1ro, 2 -> even2, else bell4."""
    cfg = getattr(model, "config", None)
    in_ch = cfg.in_channels if cfg is not None else 4
    return {1: "even1ro", 2: "even2"}.get(in_ch, "bell4")


@torch.no_grad()
def classify_shard(
    *,
    model: torch.nn.Module,
    shard,
    path: Path,
    input_repr: str,
    num_classes: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Run the classifier over every shot of a loaded shard -> logits (n, C)."""
    n = int(shard.y.shape[0])
    logits = np.empty((n, num_classes), dtype=np.float32)
    non_blocking = device.type == "cuda"
    for start in range(0, n, batch_size):
        indices = np.arange(start, min(start + batch_size, n))
        batch = _materialize_batch(shard, indices, path, input_repr)
        x = batch["inputs"].to(device=device, non_blocking=non_blocking)
        out = model(x)["class_logits"].float().cpu().numpy()
        logits[start : start + len(indices)] = out
    return logits


def _output_is_current(dst: Path, n_shots: int) -> bool:
    """True iff ``dst`` already holds a complete relabel of ``n_shots`` shots."""
    try:
        with np.load(dst, allow_pickle=False) as data:
            return (
                "offline_agree" in data.files
                and int(np.asarray(data["offline_agree"]).shape[0]) == n_shots
            )
    except Exception:  # noqa: BLE001 -- corrupt/partial file -> redo
        return False


def relabel_file(
    *,
    src: Path,
    dst: Path,
    model: torch.nn.Module,
    checkpoint: Path,
    input_repr: str,
    device: torch.device,
    batch_size: int,
    overwrite: bool,
) -> dict:
    metadata = read_metadata(src)
    shard = _load_shard(src, "label")
    n = int(shard.y.shape[0])

    if dst.exists() and not overwrite and _output_is_current(dst, n):
        return {"src": str(src), "dst": str(dst), "shots": n, "skipped": True}

    num_classes = int(getattr(model, "config").num_classes)
    logits = classify_shard(
        model=model,
        shard=shard,
        path=src,
        input_repr=input_repr,
        num_classes=num_classes,
        device=device,
        batch_size=batch_size,
    )
    pred = logits.argmax(axis=1).astype(np.uint8)
    label = shard.y.astype(np.uint8)
    # The requested online target: True = classifier correct, False = wrong.
    agree = pred == label

    # Copy-through arrays (full record + sidecars) straight from the source.
    # Cluster stage-A files are repacked (raw_records_packed); raw generator
    # output still holds boolean raw_records -- pack it here so the online file
    # format is uniform either way.
    with np.load(src, allow_pickle=False) as data:
        if "raw_records_packed" in data.files:
            packed = np.asarray(data["raw_records_packed"])
            packed_shape = np.asarray(data["raw_records_shape"], dtype=np.int64)
        else:
            raw = np.asarray(data["raw_records"])
            packed = np.packbits(raw, axis=1)
            packed_shape = np.asarray(raw.shape, dtype=np.int64)
        sidecars = {
            key: np.asarray(data[key])
            for key in ("input_frame", "logical_discrepancy")
            if key in data.files
        }

    agree_rate = float(agree.mean())
    out_meta = dict(metadata)
    out_meta.update(
        {
            "generator": "logical_bell_stim.online.generate_online_data",
            "decoder_role": "online relabel: offline-classifier correctness target",
            "source_offline_file": str(src),
            "offline_checkpoint": str(checkpoint),
            "offline_input_repr": input_repr,
            "training_target": "offline_agree",
            "offline_agree_definition": (
                "1 iff the offline classifier's decode (offline_pred = argmax of "
                "offline_logits over the full measured+readout record) equals the "
                "ground-truth 4-class label; a net trained on it from a reduced "
                "input predicts P(offline-correct | input), a verifier/"
                "postselection signal, not a logical decode"
            ),
            "offline_pred_matches_label_rate": agree_rate,
            "stored_arrays": [
                "raw_records_packed",
                "raw_records_shape",
                "label",
                "input_frame",
                "logical_discrepancy",
                "offline_logits",
                "offline_pred",
                "offline_agree",
                "metadata_json",
            ],
        },
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.npz")  # atomic publish, survives kills
    np.savez_compressed(
        tmp,
        raw_records_packed=packed,
        raw_records_shape=packed_shape,
        label=label,
        offline_logits=logits,
        offline_pred=pred,
        offline_agree=agree,
        metadata_json=np.array(json.dumps(out_meta, sort_keys=True)),
        **sidecars,
    )
    tmp.replace(dst)
    return {
        "src": str(src),
        "dst": str(dst),
        "shots": n,
        "skipped": False,
        "agree_rate": agree_rate,
    }


def derive_output_name(src: Path) -> str:
    stem = src.stem
    if stem.startswith("bell_offline"):
        stem = "bell_online" + stem[len("bell_offline") :]
    else:
        stem = "bell_online_" + stem
    return stem + ".npz"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Relabel offline logical-Bell shots with the trained offline classifier: "
            "store its decode + the offline_agree correctness bit (True = correct)."
        ),
    )
    parser.add_argument("checkpoint", type=Path, help="trained offline classifier .pt")
    parser.add_argument("data", nargs="+", help="offline .npz files or glob patterns")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("logical_bell_stim/online/data"),
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="redo files whose output already exists (default: skip complete ones)",
    )
    args = parser.parse_args()

    device = choose_device(args.device)
    paths = expand_paths(args.data)
    model = load_offline_model(args.checkpoint, device)
    input_repr = infer_input_repr(model)
    print(
        f"device={device} cuda_available={torch.cuda.is_available()} "
        f"files={len(paths)} input_repr={input_repr} checkpoint={args.checkpoint}",
        flush=True,
    )

    start = time.perf_counter()
    total_shots = 0
    agree_shots = 0.0
    for src in paths:
        dst = args.output_dir / derive_output_name(src)
        info = relabel_file(
            src=src,
            dst=dst,
            model=model,
            checkpoint=args.checkpoint,
            input_repr=input_repr,
            device=device,
            batch_size=args.batch_size,
            overwrite=args.overwrite,
        )
        if info["skipped"]:
            print(f"skip (complete) {info['dst']}", flush=True)
            continue
        total_shots += info["shots"]
        agree_shots += info["agree_rate"] * info["shots"]
        print(
            f"wrote {info['dst']} shots={info['shots']} "
            f"agree_rate={info['agree_rate']:.4f}",
            flush=True,
        )
    if total_shots:
        print(
            f"overall agree_rate={agree_shots / total_shots:.4f} over {total_shots} shots",
            flush=True,
        )
    print(f"done {len(paths)} files in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
