"""Logical-|0> noisy-readout dataset with the round count decoupled from d.

Same circuit, same noise model, same labelling and same on-disk format as
`20260824/gen_dataset.py` -- the ONLY difference is that the number of
syndrome-extraction rounds R is a free parameter instead of being fixed to the code
distance. `20260824/build_circuit.py` already takes `rounds`; the generator did not.

Why this is a separate file rather than a monkeypatch of the 20260824 generator:
its `make_part` writes `"rounds": d` into every part's `metadata_json` as a
literal. Patching only `build_circuit` would produce R=3 data carrying a metadata
claim of R=d -- files that lie about themselves. The part-making body below is
otherwise that function, with `rounds` threaded through the circuit, the detector
shape, the metadata and the filename.

The filename carries the round count (`d{d}_r{R}_p..._ID{seed}.npz`), so a
depth-R set can never be confused with, or silently globbed alongside, the R=d
set even in one directory.

    python 20260828/gen_dataset_depth.py <out_dir> --rounds 3 --distances 5,7,9 \\
        --shots 100000000 --shots-per-part 1000000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pymatching
import stim

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20260824"))
from build_circuit import build_circuit, detector_shape  # noqa: E402

SAMPLE_CHUNK = 100_000
FILENAME = "d{d}_r{r}_p{p}_q{q}_ro{ro}_ID{seed}.npz"


def part_path(out_dir, d, r, p, q, ro, seed):
    return Path(out_dir) / FILENAME.format(d=d, r=r, p=p, q=q, ro=ro, seed=seed)


def make_part(job):
    """Generate one part file. Runs in a pool worker."""
    d, rounds, p, q, ro, seed, shots, out_dir = job
    path = part_path(out_dir, d, rounds, p, q, ro, seed)
    if path.exists():
        return (d, seed, 0, None, 0.0, "skipped")

    circuit = build_circuit(d, rounds=rounds, p=p, q=q, p_readout=ro)
    matcher = pymatching.Matching.from_detector_error_model(circuit.detector_error_model())
    sampler = circuit.compile_detector_sampler(seed=seed * 1_000_003 + d)
    n_det = circuit.num_detectors
    shape = detector_shape(d, rounds=rounds)
    assert n_det == int(np.prod(shape)), (n_det, shape)

    packed_chunks = []
    y = np.empty(shots, dtype=np.uint8)
    obs_all = np.empty(shots, dtype=np.uint8)
    pred_all = np.empty(shots, dtype=np.uint8)
    weight_all = np.empty(shots, dtype=np.float32)

    t0 = time.perf_counter()
    done = 0
    while done < shots:
        n = min(SAMPLE_CHUNK, shots - done)
        dets, obs = sampler.sample(n, separate_observables=True)
        pred, weights = matcher.decode_batch(dets, return_weights=True)
        pred = pred[:, 0].astype(np.uint8)
        obs = obs[:, 0].astype(np.uint8)
        packed_chunks.append(np.packbits(dets, axis=1))
        y[done:done + n] = (pred == obs).astype(np.uint8)
        obs_all[done:done + n] = obs
        pred_all[done:done + n] = pred
        weight_all[done:done + n] = np.asarray(weights, dtype=np.float32).ravel()
        done += n
    packed = np.concatenate(packed_chunks, axis=0)
    del packed_chunks

    metadata = {
        "distance": d, "rounds": int(rounds), "p": p, "q": q, "p_readout": ro,
        "shots": int(shots), "seed": int(seed), "n_detectors": int(n_det),
        "input_shape": [int(shots), *shape],
        "input_layout": "shots,time,rows,cols",
        "primary_label": "y_correct",
        "primary_label_definition": (
            "1 iff pymatching (MWPM on the circuit's detector error model) predicted "
            "the sampled logical observable"
        ),
        "final_round_convention": (
            "NOT perfect: X_ERROR(p_readout) on every data qubit before a noiseless "
            "data measurement, so readout faults live only in detector layer R+1"
        ),
        "invisibility": "train with --drop-final-layer; the gate never sees layer R+1",
        "rounds_convention": (
            f"R={rounds} syndrome-extraction rounds, DECOUPLED from the code distance "
            f"(the 20260824 set uses R=d). Detector layers = R+1 = {rounds + 1}; with "
            f"--drop-initial-layer --drop-final-layer the gate sees {rounds + 1 - 2}."
        ),
        "sampler": f"stim {stim.__version__}",
        "decoder": f"pymatching {pymatching.__version__} from_detector_error_model",
        "generator": "20260828/gen_dataset_depth.py",
    }

    tmp = path.with_name(path.stem + f".tmp{os.getpid()}.npz")
    np.savez_compressed(
        tmp,
        syndromes_packed=packed,
        syndromes_shape=np.asarray([shots, *shape], dtype=np.int64),
        y_correct=y,
        actual_logical=obs_all,
        prediction=pred_all,
        mwpm_weight=weight_all,
        n_shots=np.int64(shots),
        metadata_json=json.dumps(metadata, sort_keys=True),
    )
    os.replace(tmp, path)
    total_s = time.perf_counter() - t0
    return (d, seed, int(shots), float(1.0 - y.mean()), total_s, path.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir")
    ap.add_argument("--rounds", type=int, required=True,
                    help="syndrome-extraction rounds R, independent of d")
    ap.add_argument("--distances", default="5,7,9")
    ap.add_argument("--shots", type=int, default=100_000_000, help="shots per distance")
    ap.add_argument("--shots-per-part", type=int, default=1_000_000)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("-p", type=float, default=0.02)
    ap.add_argument("-q", type=float, default=0.02)
    ap.add_argument("--p-readout", type=float, default=0.02)
    ap.add_argument("--time-limit-sec", type=float, default=84_600.0)
    args = ap.parse_args()

    if args.rounds < 1:
        raise SystemExit("--rounds must be >= 1")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    workers = args.workers or int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
    distances = [int(x) for x in args.distances.split(",") if x.strip()]
    n_parts = args.shots // args.shots_per_part
    if args.shots % args.shots_per_part:
        raise SystemExit("--shots must be a multiple of --shots-per-part")

    jobs = [
        (d, args.rounds, args.p, args.q, args.p_readout, seed, args.shots_per_part, str(out))
        for d in distances
        for seed in range(1, n_parts + 1)
        if not part_path(out, d, args.rounds, args.p, args.q, args.p_readout, seed).exists()
    ]
    print(f"workers={workers} distances={distances} rounds={args.rounds} "
          f"parts/distance={n_parts} shots/part={args.shots_per_part} "
          f"pending_parts={len(jobs)}", flush=True)
    for d in distances:
        c = build_circuit(d, rounds=args.rounds, p=args.p, q=args.q, p_readout=args.p_readout)
        print(f"  d={d}: {c.num_detectors} detectors, volume "
              f"{detector_shape(d, rounds=args.rounds)}", flush=True)

    start = time.perf_counter()
    stats = {d: [0, 0] for d in distances}
    done = 0
    with Pool(processes=workers) as pool:
        for d, seed, shots, ler, secs, name in pool.imap_unordered(make_part, jobs):
            done += 1
            if name == "skipped":
                continue
            stats[d][0] += shots
            stats[d][1] += int(round(ler * shots))
            if done % 20 == 0 or done == len(jobs):
                el = time.perf_counter() - start
                rate = done / el
                print(f"  {done}/{len(jobs)} parts  {el/60:.1f} min elapsed  "
                      f"eta {(len(jobs)-done)/rate/60:.1f} min  last d={d} seed={seed} "
                      f"LER={ler:.5f} ({secs:.0f}s)", flush=True)
            if time.perf_counter() - start > args.time_limit_sec:
                print("time budget reached; finishing in-flight parts then stopping",
                      flush=True)
                pool.terminate()
                break

    print("=== summary ===", flush=True)
    for d in distances:
        n, w = stats[d]
        if n:
            print(f"d={d}: {n:,} new shots  LER={w/n:.6f}", flush=True)
    print(f"wall {(time.perf_counter()-start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
