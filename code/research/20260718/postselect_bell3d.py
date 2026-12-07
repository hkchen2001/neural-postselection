"""Log-odds postselection sweep for the 3D Bell (bell3d) confidence gate.

The 3D analogue of 20260709/postselect_online.py: evaluates the 20260718
``bell3d_models/d{d}_bell3d_online.pt`` gates on the HELD-OUT val split of the
20260717 bell3d dataset (p_bell = q = p_data = 0.025, rounds = d), streaming
the measured syndrome volume only and thresholding on the raw
``confidence_logit``:

    baseline_error     = 1 - mwpm_agree rate      (MWPM's raw error)
    postselected_error = MWPM error among the accepted subset

Val-split reproduction: bell3d/train.py used offline.train.split_train_val,
which holds out the LAST ceil(val_fraction * N) of the sorted glob — d5/d7
trained with VAL_FRACTION=0.1 (20 of 200 files), d9/d11 with 0.02 (4 files).
EVAL_FILES=<int> takes the last n files, always a subset of the val split.

Output .npz = the 20260601/20260709 per-threshold tally schema (no shots
stored). Config via env vars: DISTANCE (required), VAL_FRACTION, EVAL_FILES,
CKPT, DATA_GLOB, OUTPUT, BATCH_SIZE, LOGIT_MIN/MAX, N_THRESH, ACCEPT_TARGETS.
"""
from __future__ import annotations

# Handle help before imports or environment-driven simulation setup.
if __name__ == "__main__":
    import sys as _cli_sys
    if any(arg in ("-h", "--help") for arg in _cli_sys.argv[1:]):
        print(__doc__ or "Environment-configured research utility.")
        print("\nConfiguration uses environment variables. See docs/REPRODUCING.md; set input and output paths explicitly.")
        raise SystemExit(0)


import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO / "logical_bell_stim"))

from bell3d.data import build_bell3d_dataloader, default_num_workers  # noqa: E402
from bell3d.model import Bell3DModelConfig, build_model  # noqa: E402

SAVE_EVERY_SECONDS = 300.0

DEFAULT_LOGIT_MIN = -15.0
DEFAULT_LOGIT_MAX = 35.0
DEFAULT_N_THRESH = 501  # step 0.1 in log-odds
DEFAULT_ACCEPT_TARGETS = "0.99,0.95,0.90,0.80,0.50"


def env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def env_int(name: str, default: int) -> int:
    return int(env_str(name, str(default)))


def env_float(name: str, default: float) -> float:
    return float(env_str(name, str(default)))


def resolve_val_files(data_glob: str, val_fraction: float, eval_files: str) -> list[Path]:
    matches = sorted(glob.glob(data_glob))
    if not matches:
        raise FileNotFoundError(f"no files matched: {data_glob}")
    paths = [Path(m) for m in matches]
    n_val = max(1, int(math.ceil(len(paths) * val_fraction)))
    if n_val >= len(paths):
        raise ValueError("val split leaves no files")
    val = paths[-n_val:]
    if eval_files == "val":
        return val
    n = int(eval_files)
    if n > n_val:
        raise ValueError(f"EVAL_FILES={n} exceeds the {n_val}-file val split")
    return val[-n:]


def load_model(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = Bell3DModelConfig(**ckpt["model_config"])
    model = build_model(config).to(device)
    sd = ckpt.get("uncompiled_model_state_dict", ckpt["model_state_dict"])
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()
    # Stamp the trained input variant so scorers can auto-apply it (absent in
    # pre-20260729 checkpoints = raw record volumes).
    model.input_format = ckpt.get("train_args", {}).get("input_format", "raw")
    return model, ckpt


def write_summary(
    output: Path,
    *,
    logit_thresholds: np.ndarray,
    n_total: int,
    n_correct: int,
    n_kept: np.ndarray,
    n_kept_correct: np.ndarray,
    distance: int,
    checkpoint: Path,
    val_files: list[Path],
    extra_meta: dict,
) -> None:
    n_total_safe = max(n_total, 1)
    acceptance = n_kept.astype(np.float64) / n_total_safe
    safe_kept = np.where(n_kept > 0, n_kept, 1).astype(np.float64)
    postselected_error = 1.0 - (n_kept_correct.astype(np.float64) / safe_kept)
    postselected_error = np.where(n_kept > 0, postselected_error, np.nan).astype(np.float32)
    baseline_error = float(1.0 - n_correct / n_total_safe) if n_total > 0 else float("nan")
    conf_equiv = (1.0 / (1.0 + np.exp(-logit_thresholds.astype(np.float64)))).astype(np.float32)

    metadata = {
        "distance": distance,
        "checkpoint": str(checkpoint),
        "n_val_files": len(val_files),
        "n_total_evaluated": int(n_total),
        "baseline_error": baseline_error,
        "agree_rate": float(n_correct / n_total_safe) if n_total > 0 else float("nan"),
        "n_thresholds": int(len(logit_thresholds)),
        "threshold_space": "logit (log-odds MWPM-correct); thresholds[]=sigmoid(logit_thresholds[])",
        "target": "mwpm_agree (1 = MWPM decoded this shot's joint Z_L correctly)",
        "format_note": (
            "bell3d-gate log-odds postselection sweep over the held-out val "
            "split of the 20260717 volume data. y_correct=mwpm_agree; "
            "baseline_error is MWPM's raw error, postselected_error its error "
            "on the accepted subset. Tally only, no shots stored."
        ),
        **extra_meta,
    }

    tmp = output.with_name(output.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        logit_thresholds=logit_thresholds.astype(np.float32),
        thresholds=conf_equiv,
        n_total=np.int64(n_total),
        n_correct=np.int64(n_correct),
        n_kept=n_kept.astype(np.int64),
        n_kept_correct=n_kept_correct.astype(np.int64),
        acceptance_rate=acceptance.astype(np.float32),
        postselected_error=postselected_error,
        baseline_error=np.float32(baseline_error),
        metadata_json=np.array(json.dumps(metadata, sort_keys=True)),
    )
    os.replace(tmp, output)


def print_summary(
    *,
    logit_thresholds: np.ndarray,
    n_total: int,
    n_correct: int,
    n_kept: np.ndarray,
    n_kept_correct: np.ndarray,
    accept_targets: list[float],
) -> None:
    if n_total == 0:
        print("  (no shots yet)", flush=True)
        return
    baseline_err = 1.0 - n_correct / n_total
    print(f"  baseline (no postsel): error = {baseline_err:.6g}  on n={n_total}", flush=True)
    acceptance = n_kept.astype(np.float64) / n_total
    print("\n  --- at fixed acceptance targets ---", flush=True)
    print(f"  {'target':>8s} {'logit':>8s} {'accept':>10s} {'error':>12s} {'reduction':>11s} {'n_kept_wrong':>13s}", flush=True)
    for a in accept_targets:
        meets = np.nonzero(acceptance >= a)[0]
        if len(meets) == 0:
            print(f"  {a:8.2%} {'--':>8s}  (no threshold reaches this acceptance)", flush=True)
            continue
        i = int(meets[-1])
        z = float(logit_thresholds[i])
        k = int(n_kept[i]); kc = int(n_kept_correct[i])
        err = (1.0 - kc / k) if k > 0 else float("nan")
        red = baseline_err / err if (k > 0 and err > 0) else float("inf")
        print(f"  {a:8.2%} {z:8.2f} {acceptance[i]:10.4f} {err:12.6g} {red:10.2f}x {k - kc:13d}", flush=True)


@torch.no_grad()
def main() -> None:
    distance = env_int("DISTANCE", 0)
    if distance <= 0:
        sys.stderr.write("ERROR: set DISTANCE env var\n")
        sys.exit(1)

    bell_base = env_str("BELL_BASE", "/scratch/gpfs/SARANGG/hc3285/logical_bell_stim")
    data_glob = env_str(
        "DATA_GLOB",
        f"{bell_base}/20260717/online_data/d{distance}/frameI/bell3d_online_d{distance}_*.npz",
    )
    ckpt = Path(env_str(
        "CKPT",
        f"{bell_base}/20260718/bell3d_models/d{distance}_bell3d_online.pt",
    ))
    out_dir = Path(env_str("OUT_DIR", f"{bell_base}/20260718/results_bell3d_postsel"))
    output = Path(env_str("OUTPUT", str(out_dir / f"d{distance}_bell3d_postsel.npz")))

    # Must match the distance's TRAINING val_fraction (d5/d7 = 0.1, d9/d11 = 0.02).
    val_fraction = env_float("VAL_FRACTION", 0.1 if distance in (5, 7) else 0.02)
    eval_files = env_str("EVAL_FILES", "4")  # "val" | integer (last n of the val split)
    batch_size = env_int("BATCH_SIZE", 2048)
    num_workers = env_int("NUM_WORKERS", default_num_workers())
    logit_min = env_float("LOGIT_MIN", DEFAULT_LOGIT_MIN)
    logit_max = env_float("LOGIT_MAX", DEFAULT_LOGIT_MAX)
    n_thresh = env_int("N_THRESH", DEFAULT_N_THRESH)
    time_limit = env_float("TIME_LIMIT_SEC", 82800.0)
    accept_targets = [
        float(a) for a in env_str("ACCEPT_TARGETS", DEFAULT_ACCEPT_TARGETS).split(",") if a
    ]

    output.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt.exists():
        sys.stderr.write(f"ERROR: checkpoint not found: {ckpt}\n")
        sys.exit(2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_files = resolve_val_files(data_glob, val_fraction, eval_files)

    print("=" * 64, flush=True)
    print(f"bell3d-gate loglik postsel sweep  distance={distance}", flush=True)
    print(f"  eval_files={eval_files}  n_files={len(val_files)}  batch={batch_size}", flush=True)
    print(f"  val_fraction={val_fraction} (train split reproduced)", flush=True)
    print(f"  checkpoint={ckpt}", flush=True)
    print(f"  output={output}  device={device}", flush=True)
    print("=" * 64, flush=True)

    model, ckpt_meta = load_model(ckpt, device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None

    loader = build_bell3d_dataloader(
        val_files,
        batch_size=batch_size,
        shuffle_files=False,
        shuffle_samples=False,
        seed=0,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        target_key="mwpm_agree",
    )

    logit_thresholds = np.linspace(logit_min, logit_max, n_thresh).astype(np.float32)
    n_kept = np.zeros(len(logit_thresholds), dtype=np.int64)
    n_kept_correct = np.zeros(len(logit_thresholds), dtype=np.int64)
    n_total = 0
    n_correct = 0

    extra_meta = {
        "train_best_loss": float(ckpt_meta.get("best_loss", float("nan"))),
        "train_epoch": int(ckpt_meta.get("epoch", -1)),
        "eval_files_mode": eval_files,
        "val_fraction": val_fraction,
        "logit_grid": [logit_min, logit_max, n_thresh],
        "accept_targets": accept_targets,
    }

    t_start = time.time()
    t_last_save = t_start
    non_blocking = device.type == "cuda"

    for batch in loader:
        elapsed = time.time() - t_start
        if elapsed > time_limit - 60:
            print(f"[time check] {elapsed:.0f}s elapsed; stopping early", flush=True)
            break

        x = batch["inputs"].to(device=device, non_blocking=non_blocking)
        x = x.contiguous(memory_format=torch.channels_last_3d)
        y = batch["y"].numpy().astype(bool)

        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                out = model(x)
        else:
            out = model(x)
        logits = out["confidence_logit"].float().cpu().numpy().astype(np.float32)

        accepted = logits[:, None] >= logit_thresholds[None, :]
        n_kept += accepted.sum(axis=0)
        n_kept_correct += (accepted & y[:, None]).sum(axis=0)
        n_total += y.shape[0]
        n_correct += int(y.sum())

        del x, out, logits, accepted

        if (n_total // batch_size) % 50 == 0:
            rate = n_total / max(elapsed, 1e-9)
            baseline_err = 1.0 - n_correct / max(n_total, 1)
            print(
                f"  evaluated={n_total:>10d}  baseline_err={baseline_err:.4g}  "
                f"rate={rate:8.1f}/s  elapsed={elapsed:6.0f}s",
                flush=True,
            )

        if time.time() - t_last_save >= SAVE_EVERY_SECONDS:
            write_summary(
                output, logit_thresholds=logit_thresholds, n_total=n_total,
                n_correct=n_correct, n_kept=n_kept, n_kept_correct=n_kept_correct,
                distance=distance, checkpoint=ckpt, val_files=val_files,
                extra_meta=extra_meta,
            )
            t_last_save = time.time()
            print(f"  [checkpoint] saved running tally -> {output}", flush=True)

    write_summary(
        output, logit_thresholds=logit_thresholds, n_total=n_total,
        n_correct=n_correct, n_kept=n_kept, n_kept_correct=n_kept_correct,
        distance=distance, checkpoint=ckpt, val_files=val_files,
        extra_meta=extra_meta,
    )

    print("\n=== final summary ===", flush=True)
    print_summary(
        logit_thresholds=logit_thresholds, n_total=n_total, n_correct=n_correct,
        n_kept=n_kept, n_kept_correct=n_kept_correct, accept_targets=accept_targets,
    )
    print(f"\nDONE  wall time: {time.time() - t_start:.0f}s  output: {output}", flush=True)


if __name__ == "__main__":
    main()
