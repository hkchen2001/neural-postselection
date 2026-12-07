"""Log-odds postselection sweep for the ONLINE logical-Bell confidence gate.

Mirrors 20260601/postselect_loglik.py (threshold on the model's raw log-odds
`confidence_logit`, tally per-threshold, produce the error-vs-acceptance curve)
but adapted to the online gate trained in 20260703:

  * The gate is a *verifier*, not a decoder. Its logit is the log-odds that the
    OFFLINE (20260630 even2) classifier will decode a shot correctly, given the
    layer-0 measured syndrome ONLY. So `y_correct` here is `offline_agree`
    (written by generate_online_data.py), and:
        baseline_error       = 1 - agree_rate        (offline decoder's raw error)
        postselected_error   = offline error on the ACCEPTED subset
        reduction            = baseline_error / postselected_error
    i.e. this measures whether gating on the online confidence keeps a
    lower-error subset of shots BEFORE the readout layer exists.

  * Shots are not CPU-generated; they are streamed from the pre-generated
    20260702_online data on disk. We evaluate the HELD-OUT val split (the last
    `--val-fraction` of the sorted glob, exactly the files train.py held out) so
    the sweep is not contaminated by training data.

Threshold on the raw logit (not sigmoid) for the same reason as 20260601: at
large d the gate is confident (agree_rate ~0.98), so `sigmoid(logit)` piles up
against 1.0 and a [0,1] grid has no resolution in the discriminating tail. The
logit is unbounded and the model's native output; a uniform grid in logit space
gives geometric resolution in the failure probability. Sigmoid is monotone, so
the accepted SETS are identical to confidence-thresholding.

Output .npz (per-threshold tally; no shots stored) -- same schema as 20260601:
  logit_thresholds[T]   float32  uniform grid in log-odds (the actual cutoffs)
  thresholds[T]         float32  sigmoid(logit_thresholds) = confidence equiv.
  n_total               int64    shots evaluated
  n_correct             int64    shots with offline_agree=1
  n_kept[T]             int64    shots with logit >= logit_thresholds[t]
  n_kept_correct[T]     int64    kept-and-agree at each threshold
  acceptance_rate[T]    float32  n_kept / n_total
  postselected_error[T] float32  1 - n_kept_correct/n_kept (nan where n_kept=0)
  baseline_error        float32  1 - n_correct/n_total
  metadata_json         str

Read-only imports from logical_bell_stim/online + offline; nothing outside
20260704/ is modified. Config is via env vars (see the SLURM script / readme).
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
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO / "logical_bell_stim"))

from online.data import build_online_dataloader, default_num_workers  # noqa: E402
from online.model import OnlineModelConfig, build_model  # noqa: E402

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
        n = int(eval_files)
        return paths[-n:]
    # default: the val split train.py held out = last ceil(frac*N) files
    import math

    n_val = max(1, int(math.ceil(len(paths) * val_fraction)))
    if n_val >= len(paths):
        raise ValueError("val split leaves no files")
    return paths[-n_val:]


def load_model(checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = OnlineModelConfig(**ckpt["model_config"])
    model = build_model(config).to(device)
    sd = ckpt.get("uncompiled_model_state_dict", ckpt["model_state_dict"])
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()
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
        "threshold_space": "logit (log-odds offline-decoder-correct); thresholds[]=sigmoid(logit_thresholds[])",
        "target": "offline_agree (1 = offline even2 decoder correct on this shot)",
        "format_note": (
            "Online-gate log-odds postselection sweep over the held-out val split "
            "of 20260702_online. y_correct=offline_agree; baseline_error is the "
            "offline decoder's raw error, postselected_error its error on the "
            "accepted subset. Tally only, no shots stored."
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

    bell_base = env_str("BELL_BASE", "/scratch/gpfs/SARANGG/hc3285/logical_bell_stim")
    frame = env_str("FRAME", "I")
    data_dir = env_str("DATA_DIR", f"{bell_base}/20260702_online/online_data")
    data_glob = env_str(
        "DATA_GLOB",
        f"{data_dir}/d{distance}/frame{frame}/bell_online_d{distance}_*.npz",
    )
    ckpt = Path(env_str(
        "CKPT",
        f"{bell_base}/20260703/online_models/d{distance}_bell_online.pt",
    ))
    out_dir = Path(env_str("OUT_DIR", f"{bell_base}/20260704/results"))
    output = Path(env_str("OUTPUT", str(out_dir / f"d{distance}_online_postsel.npz")))

    val_fraction = env_float("VAL_FRACTION", 0.1)
    eval_files = env_str("EVAL_FILES", "val")  # "val" | "all" | integer
    batch_size = env_int("BATCH_SIZE", 8192)
    num_workers = env_int("NUM_WORKERS", default_num_workers())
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
    print(f"online-gate loglik postsel sweep  distance={distance}", flush=True)
    print(f"  eval_files={eval_files}  n_files={len(val_files)}  batch={batch_size}", flush=True)
    print(f"  logit grid=[{logit_min},{logit_max}] x {n_thresh}", flush=True)
    print(f"  checkpoint={ckpt}", flush=True)
    print(f"  data_glob={data_glob}", flush=True)
    print(f"  output={output}  device={device}", flush=True)
    print("=" * 64, flush=True)

    model, ckpt_meta = load_model(ckpt, device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None

    loader = build_online_dataloader(
        val_files,
        batch_size=batch_size,
        shuffle_files=False,
        shuffle_samples=False,
        seed=0,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        target_key="offline_agree",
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
        x = x.contiguous(memory_format=torch.channels_last)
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

        if (n_total // batch_size) % 20 == 0:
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
