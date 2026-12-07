"""Streaming log-odds postselection sweep: generate p=0.01 shots on the fly.

The 20260709 lesson applied to the 3D gate: an evaluation-only noise point
needs NO dataset on disk — tallies are the record. Each chunk of shots is
Stim-sampled from the detector-complete bell3d circuit, MWPM-labeled with
PyMatching (exactly generate_online_data.py's labeling), scattered onto the
even grid (exactly bell3d/data.py's input build, readout layer withheld),
scored by a FIXED checkpoint (default: the 20260718 p=0.025 gates -> zero-shot
transfer), tallied over the log-odds grid, and discarded.

Also dumps per-shot (logits, mwpm_agree) for the FIRST DUMP_SHOTS shots to
<ANALYSIS_DIR>/d{d}_bell3d_logits_p01.npz for the signed-logit PDF figure
(the only per-shot artifact; the postsel curve itself is tally-only, 20260601
schema via ../postselect_bell3d.write_summary).

Config via env: DISTANCE (required), P (noise, default 0.01), SHOTS,
CHUNK_SHOTS, BATCH_SIZE, SEED, CKPT, OUTPUT, DUMP_SHOTS, DUMP_PATH,
LOGIT_MIN/MAX, N_THRESH, ACCEPT_TARGETS, TIME_LIMIT_SEC.
"""
from __future__ import annotations

# Handle help before imports or environment-driven simulation setup.
if __name__ == "__main__":
    import sys as _cli_sys
    if any(arg in ("-h", "--help") for arg in _cli_sys.argv[1:]):
        print(__doc__ or "Environment-configured research utility.")
        print("\nConfiguration uses environment variables. See docs/REPRODUCING.md; set input and output paths explicitly.")
        raise SystemExit(0)


import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO / "logical_bell_stim"))
sys.path.insert(0, str(REPO / "20260718"))

from bell3d.circuit import build_bell3d, build_matching  # noqa: E402
from bell3d.data import get_grid_layout  # noqa: E402
from postselect_bell3d import (  # noqa: E402
    DEFAULT_ACCEPT_TARGETS, DEFAULT_LOGIT_MAX, DEFAULT_LOGIT_MIN,
    DEFAULT_N_THRESH, env_float, env_int, env_str, load_model,
    print_summary, write_summary,
)

SAVE_EVERY_SECONDS = 300.0


@torch.no_grad()
def main() -> None:
    distance = env_int("DISTANCE", 0)
    if distance <= 0:
        sys.stderr.write("ERROR: set DISTANCE env var\n")
        sys.exit(1)

    bell_base = env_str("BELL_BASE", "/scratch/gpfs/SARANGG/hc3285/logical_bell_stim")
    p = env_float("P", 0.01)
    shots_total = env_int("SHOTS", 100_000_000)
    chunk_shots = env_int("CHUNK_SHOTS", 65_536)
    batch_size = env_int("BATCH_SIZE", {5: 2048, 7: 1024}.get(distance, 512))
    seed = env_int("SEED", 1)
    ckpt = Path(env_str(
        "CKPT", f"{bell_base}/20260718/bell3d_models/d{distance}_bell3d_online.pt",
    ))
    output = Path(env_str(
        "OUTPUT",
        f"{bell_base}/20260718/results_bell3d_postsel_p01/d{distance}_bell3d_postsel.npz",
    ))
    dump_shots = env_int("DUMP_SHOTS", 5_000_000)
    dump_path = Path(env_str(
        "DUMP_PATH", f"{bell_base}/20260718/analysis/d{distance}_bell3d_logits_p01.npz",
    ))
    logit_min = env_float("LOGIT_MIN", DEFAULT_LOGIT_MIN)
    logit_max = env_float("LOGIT_MAX", DEFAULT_LOGIT_MAX)
    n_thresh = env_int("N_THRESH", DEFAULT_N_THRESH)
    time_limit = env_float("TIME_LIMIT_SEC", 82800.0)
    accept_targets = [
        float(a) for a in env_str("ACCEPT_TARGETS", DEFAULT_ACCEPT_TARGETS).split(",") if a
    ]

    output.parent.mkdir(parents=True, exist_ok=True)
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    if not ckpt.exists():
        sys.stderr.write(f"ERROR: checkpoint not found: {ckpt}\n")
        sys.exit(2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt_meta = load_model(ckpt, device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None

    t_setup = time.time()
    bell = build_bell3d(distance=distance, rounds=distance, q=p, p_bell=p, p_data=p)
    matching = build_matching(bell)
    layout = get_grid_layout(distance, distance)
    n, r, w = layout.n_checks, layout.rounds, layout.grid_width
    measured_bits = 2 * r * n
    converter = bell.circuit.compile_m2d_converter()

    print("=" * 64, flush=True)
    print(f"bell3d STREAMING postsel sweep  distance={distance}  p=q=p_data={p}", flush=True)
    print(f"  shots={shots_total}  chunk={chunk_shots}  gpu_batch={batch_size}  seed={seed}", flush=True)
    print(f"  checkpoint={ckpt} (epoch {ckpt_meta.get('epoch')})", flush=True)
    print(f"  output={output}  dump={dump_path} (first {dump_shots})", flush=True)
    print(f"  device={device}  detectors={bell.circuit.num_detectors}  "
          f"setup={time.time() - t_setup:.1f}s", flush=True)
    print("=" * 64, flush=True)

    logit_thresholds = np.linspace(logit_min, logit_max, n_thresh).astype(np.float32)
    n_kept = np.zeros(len(logit_thresholds), dtype=np.int64)
    n_kept_correct = np.zeros(len(logit_thresholds), dtype=np.int64)
    n_total = 0
    n_correct = 0
    dump_logits: list[np.ndarray] = []
    dump_y: list[np.ndarray] = []
    n_dumped = 0
    dump_done = False

    extra_meta = {
        "mode": "streaming (stim sample + pymatching label + score per chunk; no dataset)",
        "p_bell": p, "q": p, "p_data": p, "rounds": distance, "seed": seed,
        "train_best_loss": float(ckpt_meta.get("best_loss", float("nan"))),
        "train_epoch": int(ckpt_meta.get("epoch", -1)),
        "logit_grid": [logit_min, logit_max, n_thresh],
        "accept_targets": accept_targets,
    }

    def flush_dump() -> None:
        if not dump_logits:
            return
        tmp = dump_path.with_name(dump_path.stem + ".tmp.npz")
        np.savez_compressed(
            tmp,
            logits=np.concatenate(dump_logits).astype(np.float32),
            y=np.concatenate(dump_y).astype(np.int8),
        )
        os.replace(tmp, dump_path)

    t_start = time.time()
    t_last_save = t_start
    chunk = 0
    while n_total < shots_total:
        elapsed = time.time() - t_start
        if elapsed > time_limit - 120:
            print(f"[time check] {elapsed:.0f}s elapsed; stopping early", flush=True)
            break

        n_chunk = min(chunk_shots, shots_total - n_total)
        sampler = bell.circuit.compile_sampler(seed=seed * 100_000 + chunk)
        sample = sampler.sample(n_chunk)
        dets, obs = converter.convert(measurements=sample, separate_observables=True)
        predicted = np.asarray(matching.decode_batch(dets), dtype=bool)
        y = (predicted == obs).all(axis=1)

        # bell3d/data.py input build on the in-memory record (readout withheld)
        records = bell.raw_records(sample)
        bits = records[:, :measured_bits].reshape(n_chunk, 2, r, n).astype(np.float32)
        dense = np.zeros((n_chunk, 2, r, w * w), dtype=np.float32)
        dense[:, :, :, layout.cell_index] = bits
        volumes = torch.from_numpy(dense.reshape(n_chunk, 2, r, w, w))

        logits = np.empty(n_chunk, dtype=np.float32)
        for start in range(0, n_chunk, batch_size):
            x = volumes[start : start + batch_size].to(device)
            x = x.contiguous(memory_format=torch.channels_last_3d)
            if amp_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    out = model(x)
            else:
                out = model(x)
            logits[start : start + x.shape[0]] = (
                out["confidence_logit"].float().cpu().numpy()
            )

        accepted = logits[:, None] >= logit_thresholds[None, :]
        n_kept += accepted.sum(axis=0)
        n_kept_correct += (accepted & y[:, None]).sum(axis=0)
        n_total += n_chunk
        n_correct += int(y.sum())

        if n_dumped < dump_shots:
            take = min(n_chunk, dump_shots - n_dumped)
            dump_logits.append(logits[:take].copy())
            dump_y.append(y[:take].astype(np.int8))
            n_dumped += take
        elif not dump_done:
            flush_dump()
            dump_logits, dump_y = [], []
            dump_done = True
            print(f"  [dump] wrote {n_dumped} per-shot logits -> {dump_path}", flush=True)

        chunk += 1
        if chunk % 20 == 0:
            rate = n_total / max(time.time() - t_start, 1e-9)
            baseline_err = 1.0 - n_correct / max(n_total, 1)
            eta_h = (shots_total - n_total) / max(rate, 1e-9) / 3600
            print(
                f"  evaluated={n_total:>10d}  baseline_err={baseline_err:.4g}  "
                f"rate={rate:8.1f}/s  eta={eta_h:5.2f}h",
                flush=True,
            )

        if time.time() - t_last_save >= SAVE_EVERY_SECONDS:
            write_summary(
                output, logit_thresholds=logit_thresholds, n_total=n_total,
                n_correct=n_correct, n_kept=n_kept, n_kept_correct=n_kept_correct,
                distance=distance, checkpoint=ckpt, val_files=[],
                extra_meta=extra_meta,
            )
            t_last_save = time.time()
            print(f"  [checkpoint] saved running tally -> {output}", flush=True)

    if not dump_done:
        flush_dump()
        print(f"  [dump] wrote {n_dumped} per-shot logits -> {dump_path}", flush=True)
    write_summary(
        output, logit_thresholds=logit_thresholds, n_total=n_total,
        n_correct=n_correct, n_kept=n_kept, n_kept_correct=n_kept_correct,
        distance=distance, checkpoint=ckpt, val_files=[],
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
