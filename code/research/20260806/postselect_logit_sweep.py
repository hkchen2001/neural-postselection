"""Log-odds postselection sweep for the dropinitfinal (bulk-layers-only) gates.

Clone of 20260731/postselect_logit_sweep.py with ONE functional delta: the
ckpt's ``drop_initial_layer`` train_arg is auto-applied to the eval loader
alongside drop_final_layer / pf_bulk (the 20260731 driver predates the flag
and would silently feed the wrong input to a dropinitfinal gate).

Threshold on the gate's raw ``confidence_logit`` over a uniform log-odds grid,
tally kept / kept-and-correct per threshold, write the 20260704-schema npz
(tally only, no shots stored). Eval split = the same held-out ID90-ID99
shards (last ceil(0.1*N) of the sorted glob) as training's val split.

Defaults point at the 20260806 epoch-tagged ckpt_snapshots (frozen because
the l0difx extended trainings overwrite the live 20260805 ckpts); override
CKPT to sweep a different gate.

Env: DISTANCE (required), CKPT, TAG, DATA_GLOB, OUT_DIR, OUTPUT, BATCH_SIZE,
NUM_WORKERS, LOGIT_MIN/LOGIT_MAX/N_THRESH, VAL_FRACTION, EVAL_FILES,
TIME_LIMIT_SEC.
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
sys.path.insert(0, str(REPO / "logical_0_preparation" / "neural_postselection"))

from data import build_dataloader, default_num_workers  # noqa: E402
from evaluate import load_checkpoint  # noqa: E402

SCRATCH = "/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation"
SAVE_EVERY_SECONDS = 300.0

DEFAULT_LOGIT_MIN = -15.0
DEFAULT_LOGIT_MAX = 25.0
DEFAULT_N_THRESH = 401  # step 0.1 in log-odds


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
    if eval_files == "all":
        return paths
    if eval_files.isdigit():
        return paths[-int(eval_files):]
    n_val = max(1, int(math.ceil(len(paths) * val_fraction)))
    if n_val >= len(paths):
        raise ValueError("val split leaves no files")
    return paths[-n_val:]


def default_snapshot(distance: int) -> str:
    snaps = sorted(glob.glob(
        f"{SCRATCH}/20260806/ckpt_snapshots/d{distance}_cascade_confidence_ep*snap.pt"
    ))
    if not snaps:
        return f"{SCRATCH}/20260805/models_dropinitfinal/d{distance}_cascade_confidence.pt"
    return snaps[-1]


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
        "correct_rate": float(n_correct / n_total_safe) if n_total > 0 else float("nan"),
        "n_thresholds": int(len(logit_thresholds)),
        "threshold_space": "logit (log-odds MWPM-correct); thresholds[]=sigmoid(logit_thresholds[])",
        "target": "y_correct (1 = MWPM on the perfect-final record decoded Z_L correctly)",
        "format_note": (
            "Logical-0 dropinitfinal-gate log-odds postselection sweep over the "
            "held-out ID90-ID99 shards of the 20260521 p=q=0.02 dataset "
            "(20260731 pattern). The ckpt's input variant (drop_final_layer/"
            "pf_bulk/drop_initial_layer) is auto-applied. Tally only, no shots "
            "stored (20260704 schema)."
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
) -> None:
    if n_total == 0:
        print("  (no shots yet)", flush=True)
        return
    baseline_err = 1.0 - n_correct / n_total
    print(f"  baseline (no postsel): error = {baseline_err:.6g}  on n={n_total}", flush=True)
    print(f"  {'logit':>8s} {'conf':>12s} {'accept':>10s} {'error':>12s} {'reduction':>11s}", flush=True)
    idx = np.linspace(0, len(logit_thresholds) - 1, 15).round().astype(int)
    for i in idx:
        z = float(logit_thresholds[i])
        conf = 1.0 / (1.0 + np.exp(-z))
        k = int(n_kept[i]); kc = int(n_kept_correct[i])
        accept = k / n_total
        err = (1.0 - kc / k) if k > 0 else float("nan")
        red = baseline_err / err if (k > 0 and err > 0) else float("inf")
        print(f"  {z:8.2f} {conf:12.6g} {accept:10.4f} {err:12.6g} {red:10.2f}x", flush=True)


@torch.no_grad()
def main() -> None:
    distance = env_int("DISTANCE", 0)
    if distance <= 0:
        sys.stderr.write("ERROR: set DISTANCE env var\n")
        sys.exit(1)

    tag = env_str("TAG", "dropinitfinal")
    data_glob = env_str(
        "DATA_GLOB",
        f"{SCRATCH}/20260521/data/d{distance}_p0.02_q0.02_ID*.npz",
    )
    ckpt = Path(env_str("CKPT", default_snapshot(distance)))
    out_dir = Path(env_str("OUT_DIR", f"{SCRATCH}/20260806/eval"))
    output = Path(env_str("OUTPUT", str(out_dir / f"d{distance}_{tag}_logit_tally.npz")))

    val_fraction = env_float("VAL_FRACTION", 0.1)
    eval_files = env_str("EVAL_FILES", "val")  # "val" | "all" | integer
    batch_size = env_int("BATCH_SIZE", 4096)
    num_workers = env_int("NUM_WORKERS", 1)
    logit_min = env_float("LOGIT_MIN", DEFAULT_LOGIT_MIN)
    logit_max = env_float("LOGIT_MAX", DEFAULT_LOGIT_MAX)
    n_thresh = env_int("N_THRESH", DEFAULT_N_THRESH)
    time_limit = env_float("TIME_LIMIT_SEC", 82800.0)

    output.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt.exists():
        sys.stderr.write(f"ERROR: checkpoint not found: {ckpt}\n")
        sys.exit(2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_files = resolve_val_files(data_glob, val_fraction, eval_files)

    print("=" * 64, flush=True)
    print(f"l0-gate loglik postsel sweep  distance={distance}  tag={tag}", flush=True)
    print(f"  eval_files={eval_files}  n_files={len(val_files)}  batch={batch_size}", flush=True)
    print(f"  logit grid=[{logit_min},{logit_max}] x {n_thresh}", flush=True)
    print(f"  checkpoint={ckpt}", flush=True)
    print(f"  output={output}  device={device}", flush=True)
    print("=" * 64, flush=True)

    model, train_args = load_checkpoint(ckpt, device)
    dfl = bool(train_args.get("drop_final_layer", False))
    pfb = bool(train_args.get("pf_bulk", False))
    dil = bool(train_args.get("drop_initial_layer", False))
    ckpt_epoch = int(torch.load(ckpt, map_location="cpu", weights_only=False).get("epoch", -1))
    print(f"  ckpt input variant: drop_final_layer={dfl} pf_bulk={pfb} "
          f"drop_initial_layer={dil} epoch={ckpt_epoch}", flush=True)

    loader = build_dataloader(
        val_files,
        batch_size=batch_size,
        shuffle_files=False,
        shuffle_samples=False,
        seed=0,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        target_key="y_correct",
        drop_final_layer=dfl,
        pf_bulk=pfb,
        drop_initial_layer=dil,
    )

    logit_thresholds = np.linspace(logit_min, logit_max, n_thresh).astype(np.float32)
    n_kept = np.zeros(len(logit_thresholds), dtype=np.int64)
    n_kept_correct = np.zeros(len(logit_thresholds), dtype=np.int64)
    n_total = 0
    n_correct = 0

    extra_meta = {
        "tag": tag,
        "drop_final_layer": dfl,
        "pf_bulk": pfb,
        "drop_initial_layer": dil,
        "ckpt_epoch": ckpt_epoch,
        "train_epochs_config": int(train_args.get("epochs", -1)),
        "eval_files_mode": eval_files,
        "val_fraction": val_fraction,
        "logit_grid": [logit_min, logit_max, n_thresh],
    }

    t_start = time.time()
    t_last_save = t_start
    non_blocking = device.type == "cuda"
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None

    for batch in loader:
        elapsed = time.time() - t_start
        if elapsed > time_limit - 60:
            print(f"[time check] {elapsed:.0f}s elapsed; stopping early", flush=True)
            break

        x = batch["syndromes"].to(device=device, non_blocking=non_blocking)
        y = batch["y_correct"].numpy().astype(bool)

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
        n_kept=n_kept, n_kept_correct=n_kept_correct,
    )
    print(f"\nDONE  wall time: {time.time() - t_start:.0f}s  output: {output}", flush=True)


if __name__ == "__main__":
    main()
