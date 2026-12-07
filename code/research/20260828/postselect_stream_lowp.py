"""Zero-shot postselection sweep at a NEW error rate, with shots streamed.

The p = 0.02 gates are applied unchanged at a lower rate (p = 0.01, p = 0.005).
No dataset is generated: at these rates the baseline LER collapses, so a useful
measurement needs 1e9-scale shots, which is ~100 GB of shards for a tally that is
a few hundred integers. Shots are therefore sampled, decoded, scored and thrown
away, and only the 20260704 two-CDF tally is kept.

Everything that could silently diverge from the trained-on path is borrowed, not
rewritten:

  * the circuit is ``20260824/build_circuit.build_circuit`` -- the same builder the
    dataset generator calls, with the same ``p = q = p_readout`` convention;
  * the sampler seed convention is ``gen_dataset.make_part``'s
    ``seed * 1_000_003 + d``, so a streamed run with SEED=k reproduces stored part
    ID k bitwise at a rate where that part exists (``test_stream_identity.py``);
  * labels come from the same ``pymatching.Matching.from_detector_error_model``;
  * the detector volume -> model tensor transform is
    ``neural_postselection.data._materialize_batch``, i.e. the training loader's own
    function, driven by the checkpoint's stored ``drop_final_layer`` /
    ``drop_initial_layer`` / ``pf_bulk`` train_args;
  * the model is rebuilt by 20260825's ``load_checkpoint_arch``;
  * the tally arithmetic, threshold grid and output schema are 20260806's
    ``write_summary`` / ``print_summary``, imported.

Env: DISTANCE (required), P (=Q=P_READOUT), CKPT, TAG, OUT_DIR, OUTPUT, SHOTS,
BATCH_SIZE, SEED, LOGIT_MIN/MAX, N_THRESH, TIME_LIMIT_SEC.

SEED splits a rate across several jobs whose tallies pool by summation (the
20260704 schema is additive in n_total / n_correct / n_kept / n_kept_correct).
"""
from __future__ import annotations

# Handle help before imports or environment-driven simulation setup.
if __name__ == "__main__":
    import sys as _cli_sys
    if any(arg in ("-h", "--help") for arg in _cli_sys.argv[1:]):
        print(__doc__ or "Environment-configured research utility.")
        print("\nConfiguration uses environment variables. See docs/REPRODUCING.md; set input and output paths explicitly.")
        raise SystemExit(0)


import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SCRATCH = "/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation"

for _p in (REPO / "20260824", REPO / "logical_0_preparation"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# ---- read our own configuration BEFORE importing the 20260825 module, which
# ---- setdefault()s DATA_GLOB / CKPT / OUT_DIR / TAG for the file-based path.
DISTANCE = int(os.environ.get("DISTANCE", "0"))
if DISTANCE <= 0:
    sys.stderr.write("ERROR: set DISTANCE\n")
    sys.exit(1)
P = float(os.environ.get("P", "0.01"))
Q = float(os.environ.get("Q", str(P)))
P_READOUT = float(os.environ.get("P_READOUT", str(P)))
TAG = os.environ.get("TAG", "st_attn")
CKPT = Path(os.environ.get(
    "CKPT", f"{SCRATCH}/20260826/ckpt_snapshots/d{DISTANCE}_{TAG}_best.pt"))
OUT_DIR = Path(os.environ.get("OUT_DIR", f"{SCRATCH}/20260828/eval"))
SEED = int(os.environ.get("SEED", "1"))
_p_slug = f"{P:g}".replace("0.", "")
OUTPUT = Path(os.environ.get(
    "OUTPUT", str(OUT_DIR / f"d{DISTANCE}_{TAG}_p{_p_slug}_s{SEED}_logit_tally.npz")))
SHOTS = int(float(os.environ.get("SHOTS", "1e9")))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8192"))
LOGIT_MIN = float(os.environ.get("LOGIT_MIN", "-10"))
LOGIT_MAX = float(os.environ.get("LOGIT_MAX", "10"))
N_THRESH = int(os.environ.get("N_THRESH", "401"))
TIME_LIMIT_SEC = float(os.environ.get("TIME_LIMIT_SEC", "82800"))
SAVE_EVERY_SEC = float(os.environ.get("SAVE_EVERY_SEC", "300"))
# AMP (added 2026-09-15; default "bf16" = behaviour unchanged): "off" scores the
# model in full FP32, for the bf16-vs-fp32 tie/ranking comparison in 20260915.
AMP = os.environ.get("AMP", "bf16")
assert AMP in ("bf16", "off"), AMP

import pymatching  # noqa: E402
import stim  # noqa: E402

from build_circuit import build_circuit  # noqa: E402
from neural_postselection.data import _materialize_batch, _ShardArrays  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "sweep_20260806", REPO / "20260806" / "postselect_logit_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)

_spec_a = importlib.util.spec_from_file_location(
    "sweep_arch_20260825", REPO / "20260825" / "postselect_logit_sweep_arch.py")
arch = importlib.util.module_from_spec(_spec_a)
_spec_a.loader.exec_module(arch)


def stream_batches(distance, p, q, ro, seed, shots, batch_size, dfl, dil, pfb):
    """Yield (tensor, y_correct) batches sampled fresh from the circuit."""
    circuit = build_circuit(distance, p=p, q=q, p_readout=ro)
    matcher = pymatching.Matching.from_detector_error_model(circuit.detector_error_model())
    sampler = circuit.compile_detector_sampler(seed=seed * 1_000_003 + distance)
    shape = tuple(int(v) for v in (distance + 1, distance - 1, distance))
    bits = int(np.prod(shape))
    assert bits == circuit.num_detectors, (bits, circuit.num_detectors)

    done = 0
    while done < shots:
        n = min(batch_size, shots - done)
        dets, obs = sampler.sample(n, separate_observables=True)
        pred = matcher.decode_batch(dets)[:, 0].astype(np.uint8)
        y = (pred == obs[:, 0].astype(np.uint8)).astype(np.uint8)
        arrays = _ShardArrays(
            packed=None, unpacked=dets.astype(np.uint8).reshape((n,) + shape),
            sample_shape=shape, bits_per_shot=bits, y_correct=y,
            y_real_correct=None, ea_gap=None)
        batch = _materialize_batch(arrays, np.arange(n), Path("<stream>"),
                                   drop_final_layer=dfl, pf_bulk=pfb,
                                   drop_initial_layer=dil)
        done += n
        yield batch["syndromes"], y.astype(bool)


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if not CKPT.exists():
        sys.stderr.write(f"ERROR: checkpoint not found: {CKPT}\n")
        sys.exit(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 64, flush=True)
    print(f"streaming low-p postsel sweep  d={DISTANCE}  tag={TAG}", flush=True)
    print(f"  eval rate p=q=ro={P}  shots={SHOTS:,}  seed={SEED}  batch={BATCH_SIZE}", flush=True)
    print(f"  checkpoint={CKPT}", flush=True)
    print(f"  output={OUTPUT}  device={device}", flush=True)
    print("=" * 64, flush=True)

    model, train_args = arch.load_checkpoint_arch(CKPT, device)
    dfl = bool(train_args.get("drop_final_layer", False))
    pfb = bool(train_args.get("pf_bulk", False))
    dil = bool(train_args.get("drop_initial_layer", False))
    train_p = train_args.get("p", train_args.get("data", "?"))
    ckpt_epoch = int(torch.load(CKPT, map_location="cpu", weights_only=False).get("epoch", -1))
    print(f"  ckpt input variant: drop_final_layer={dfl} pf_bulk={pfb} "
          f"drop_initial_layer={dil} epoch={ckpt_epoch}", flush=True)

    logit_thresholds = np.linspace(LOGIT_MIN, LOGIT_MAX, N_THRESH).astype(np.float32)
    n_kept = np.zeros(len(logit_thresholds), dtype=np.int64)
    n_kept_correct = np.zeros(len(logit_thresholds), dtype=np.int64)
    n_total = n_correct = 0

    extra_meta = {
        "tag": TAG, "drop_final_layer": dfl, "pf_bulk": pfb,
        "drop_initial_layer": dil, "ckpt_epoch": ckpt_epoch,
        "train_epochs_config": int(train_args.get("epochs", -1)),
        "logit_grid": [LOGIT_MIN, LOGIT_MAX, N_THRESH],
        "streamed": True, "stream_seed": SEED, "shots_requested": SHOTS,
        "eval_p": P, "eval_q": Q, "eval_p_readout": P_READOUT,
        "train_data_glob": str(train_args.get("data", "?")),
        "train_p": str(train_p), "zero_shot_cross_p": True,
        "sampler": f"stim {stim.__version__}",
        "decoder": f"pymatching {pymatching.__version__} from_detector_error_model",
        "format_note": (
            f"STREAMED zero-shot sweep: a gate trained at p=0.02 (20260824 data) "
            f"applied unchanged at p=q=p_readout={P}. Shots are sampled from "
            "20260824/build_circuit.py, labelled by pymatching on the circuit's "
            "DEM, transformed by the training loader's own _materialize_batch "
            "under the ckpt's input variant, scored, and discarded -- no dataset "
            "is written. Seed convention is gen_dataset.make_part's "
            "seed*1000003+d, so SEED=k reproduces stored part ID k bitwise where "
            "one exists. Tallies from different SEEDs at the same rate pool by "
            "summation. Tally only, no shots stored (20260704 schema)."
        ),
    }

    t_start = time.time()
    t_last_save = t_start
    non_blocking = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and AMP == "bf16") else None
    extra_meta["amp"] = "bf16" if amp_dtype is not None else "fp32"
    print(f"  scoring precision: {extra_meta['amp']}", flush=True)
    n_batches = 0

    def save():
        sweep.write_summary(
            OUTPUT, logit_thresholds=logit_thresholds, n_total=n_total,
            n_correct=n_correct, n_kept=n_kept, n_kept_correct=n_kept_correct,
            distance=DISTANCE, checkpoint=CKPT, val_files=[], extra_meta=extra_meta,
        )

    for x_cpu, y in stream_batches(DISTANCE, P, Q, P_READOUT, SEED, SHOTS,
                                   BATCH_SIZE, dfl, dil, pfb):
        elapsed = time.time() - t_start
        if elapsed > TIME_LIMIT_SEC - 60:
            print(f"[time check] {elapsed:.0f}s elapsed; stopping early", flush=True)
            break

        x = x_cpu.to(device=device, non_blocking=non_blocking)
        with torch.no_grad():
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
        n_batches += 1
        del x, out, logits, accepted

        if n_batches % 200 == 0:
            rate = n_total / max(elapsed, 1e-9)
            print(f"  evaluated={n_total:>12,}  baseline_err="
                  f"{1.0 - n_correct / max(n_total, 1):.4g}  n_wrong="
                  f"{n_total - n_correct:>9,}  rate={rate:8.1f}/s  "
                  f"elapsed={elapsed:6.0f}s", flush=True)

        if time.time() - t_last_save >= SAVE_EVERY_SEC:
            save()
            t_last_save = time.time()
            print(f"  [checkpoint] saved running tally -> {OUTPUT}", flush=True)

    save()
    print("\n=== final summary ===", flush=True)
    baseline = 1.0 - n_correct / max(n_total, 1)
    print(f"  streamed {n_total:,} shots at p={P}; {n_total - n_correct:,} wrong; "
          f"baseline error = {baseline:.6g}", flush=True)

    # Strided threshold table -- the full grid is hundreds of rows.
    stride = max(1, len(logit_thresholds) // 20)
    print(f"\n  {'logit':>8} {'accept':>9} {'error':>12} {'kept_wrong':>11} "
          f"{'reduction':>10}", flush=True)
    for i in range(0, len(logit_thresholds), stride):
        kept, kc = int(n_kept[i]), int(n_kept_correct[i])
        w = kept - kc
        err = (1.0 - kc / kept) if kept else float("nan")
        red = (baseline / err) if kept and err > 0 else float("inf")
        print(f"  {logit_thresholds[i]:>8.2f} {kept / max(n_total, 1):>9.4f} "
              f"{err:>12.5g} {w:>11,} {red:>9.2f}x", flush=True)

    # What the analysis reads: gain interpolated at fixed acceptance.
    acc = n_kept.astype(np.float64) / max(n_total, 1)
    err = np.where(n_kept > 0, 1.0 - n_kept_correct / np.maximum(n_kept, 1), np.nan)
    wrong = (n_kept - n_kept_correct).astype(np.float64)
    order = np.argsort(acc)
    a_s, e_s, w_s = acc[order], err[order], wrong[order]
    ok = np.isfinite(e_s) & (a_s > 0)
    print(f"\n  gain at fixed acceptance (baseline / postselected error):", flush=True)
    for t in (0.90, 0.80, 0.60, 0.40):
        if not ok.any() or t < a_s[ok].min() or t > a_s[ok].max():
            print(f"    acc={t:.0%}  unmeasured (outside the acceptance range)", flush=True)
            continue
        e_t = float(np.interp(t, a_s[ok], e_s[ok]))
        w_t = float(np.interp(t, a_s[ok], w_s[ok]))
        if w_t < 1:
            print(f"    acc={t:.0%}  no wrong shots left -- upper bound only", flush=True)
            continue
        print(f"    acc={t:.0%}  error={e_t:.4e}  gain={baseline / e_t:6.2f}x  "
              f"(kept_wrong~{w_t:,.0f}, rel.err {1 / w_t ** 0.5:.1%})", flush=True)

    print(f"\nDONE  wall time: {time.time() - t_start:.0f}s  output: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
