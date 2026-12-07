"""Generate MWPM-labeled online data for the 3D (multi-round) logical Bell prep.

The 3D analogue of the two-stage 2D pipeline (offline generation + NN relabel),
collapsed into ONE stage because the offline decoder here is MWPM, not a
trained network: every shot is batch-sampled from the detector-complete
``bell3d`` circuit and immediately decoded with PyMatching from the circuit's
detector error model. The stored correctness bit

    mwpm_agree = (MWPM-predicted observable flips == actual observable flips)

replaces ``offline_agree`` as the online training target: a student trained on
it from the measured syndrome volume (withholding the readout layer) learns
P(MWPM correct | measured syndromes) -- a verifier / postselection signal.

Output ``.npz`` per part file (atomic tmp -> rename publish; complete parts
are skipped on resubmit, so wall-time kills only cost the part in flight):

    raw_records_packed / raw_records_shape   packbits of the full record:
        [A rounds (rounds*n_checks) | B rounds (rounds*n_checks)
         | readout syndrome (2*n_checks, native-basis masked, 2D convention)]
    label                uint8   ground-truth 4-class 2*ell_z + ell_x (frame I)
    logical_discrepancy  uint8   (shots, 2) = (ell_z, ell_x)
    mwpm_pred            uint8   MWPM 4-class decode (same encoding as label)
    mwpm_agree           bool    TRAINING TARGET: True = MWPM decoded correctly
    mwpm_weight          float32 matched-error weight (log-likelihood, a free
                                 confidence side-channel like offline_logits)
    metadata_json                run parameters + layout description

Each part re-seeds its own Stim sampler with ``seed * 100_000 + part`` so a
resumed job regenerates exactly the missing parts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bell3d.circuit import Bell3DCircuit, build_bell3d, build_matching  # noqa: E402


def part_path(
    output_dir: Path, *, distance: int, p_bell: float, q: float, p_data: float,
    seed: int, part: int,
) -> Path:
    return output_dir / (
        f"bell3d_online_d{distance}_p{p_bell:g}_q{q:g}_pd{p_data:g}"
        f"_seed{seed}_part{part:03d}.npz"
    )


def part_is_complete(path: Path, shots: int) -> bool:
    try:
        with np.load(path, allow_pickle=False) as data:
            return (
                "mwpm_agree" in data.files
                and int(np.asarray(data["mwpm_agree"]).shape[0]) == shots
            )
    except Exception:  # noqa: BLE001 -- corrupt/partial file -> regenerate
        return False


def generate_part(
    *,
    bell: Bell3DCircuit,
    matching,
    shots: int,
    batch_size: int,
    stim_seed: int,
    dst: Path,
    metadata: dict,
) -> dict:
    sampler = bell.circuit.compile_sampler(seed=stim_seed)
    converter = bell.circuit.compile_m2d_converter()

    records = np.zeros((shots, bell.record_bits), dtype=np.uint8)
    label = np.zeros(shots, dtype=np.uint8)
    discrepancy = np.zeros((shots, 2), dtype=np.uint8)
    pred = np.zeros(shots, dtype=np.uint8)
    agree = np.zeros(shots, dtype=bool)
    weight = np.zeros(shots, dtype=np.float32)

    done = 0
    while done < shots:
        n = min(batch_size, shots - done)
        sample = sampler.sample(n)
        dets, obs = converter.convert(measurements=sample, separate_observables=True)
        predicted, weights = matching.decode_batch(dets, return_weights=True)
        predicted = np.asarray(predicted, dtype=bool)
        sl = slice(done, done + n)
        records[sl] = bell.raw_records(sample)
        discrepancy[sl] = obs.astype(np.uint8)
        label[sl] = 2 * obs[:, 0] + obs[:, 1]
        pred[sl] = 2 * predicted[:, 0].astype(np.uint8) + predicted[:, 1].astype(np.uint8)
        agree[sl] = (predicted == obs).all(axis=1)
        weight[sl] = weights.astype(np.float32)
        done += n

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        raw_records_packed=np.packbits(records, axis=1),
        raw_records_shape=np.asarray(records.shape, dtype=np.int64),
        label=label,
        logical_discrepancy=discrepancy,
        mwpm_pred=pred,
        mwpm_agree=agree,
        mwpm_weight=weight,
        metadata_json=np.array(json.dumps({**metadata, "stim_seed": stim_seed}, sort_keys=True)),
    )
    tmp.replace(dst)
    return {"shots": shots, "agree_rate": float(agree.mean())}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sample multi-round logical-Bell shots and label each with MWPM "
            "decoding correctness (mwpm_agree) -- the online training target."
        ),
    )
    parser.add_argument("-d", "--distance", type=int, required=True)
    parser.add_argument(
        "-r", "--rounds", type=int, default=None,
        help="syndrome-extraction rounds (default: distance)",
    )
    parser.add_argument("--p-bell", type=float, default=0.025)
    parser.add_argument(
        "-q", type=float, default=None,
        help="measurement flip probability (default: p_bell)",
    )
    parser.add_argument(
        "--p-data", type=float, default=None,
        help=(
            "per-round data depolarization on both patches, applied between "
            "consecutive rounds only -- the final tCNOT + readout block stays "
            "noiseless (default: p_bell)"
        ),
    )
    parser.add_argument("--shots", type=int, default=100_000_000, help="total raw shots")
    parser.add_argument("--shots-per-file", type=int, default=500_000)
    parser.add_argument("--batch-size", type=int, default=65_536)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--time-limit-sec", type=float, default=None,
        help="stop cleanly (between parts) after this many seconds",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="regenerate parts whose output already exists (default: skip)",
    )
    args = parser.parse_args()
    if args.shots % args.shots_per_file:
        raise SystemExit("--shots must be a multiple of --shots-per-file")

    rounds = args.rounds if args.rounds is not None else args.distance
    q = args.q if args.q is not None else args.p_bell
    p_data = args.p_data if args.p_data is not None else args.p_bell
    start = time.perf_counter()
    bell = build_bell3d(
        distance=args.distance, rounds=rounds, q=q, p_bell=args.p_bell, p_data=p_data,
    )
    matching = build_matching(bell)
    n_parts = args.shots // args.shots_per_file
    metadata = {
        "generator": "logical_bell_stim.bell3d.generate_online_data",
        "distance": args.distance,
        "rounds": rounds,
        "p_bell": args.p_bell,
        "q": q,
        "p_data": p_data,
        "p_data_convention": (
            "DEPOLARIZE1(p_data) on every data qubit of both patches after each "
            "syndrome round except the last; the final tCNOT + readout block is "
            "perfectly noiseless"
        ),
        "p_ro": 0.0,
        "frame": "I",
        "shots_per_file": args.shots_per_file,
        "seed": args.seed,
        "record_layout": (
            f"[A rounds ({rounds}x{bell.n_checks}) | B rounds ({rounds}x{bell.n_checks}) "
            f"| readout syndrome (2x{bell.n_checks}, native-basis masked: block A holds "
            "X-checks, block B holds Z-checks, measurement_qubits order)]"
        ),
        "training_target": "mwpm_agree",
        "mwpm_agree_definition": (
            "1 iff PyMatching MWPM decoding of the full detector record (from the "
            "circuit's decomposed detector error model) predicts both Bell observable "
            "flips (ell_z, ell_x) correctly; a net trained on it from the measured "
            "syndrome volume predicts P(MWPM correct | measured syndromes), a "
            "verifier/postselection signal, not a logical decode"
        ),
        "decoder": "pymatching MWPM on stim DEM (decompose_errors=True)",
        "num_detectors": bell.circuit.num_detectors,
    }
    print(
        f"d={args.distance} rounds={rounds} p_bell={args.p_bell} q={q} p_data={p_data} "
        f"record_bits={bell.record_bits} detectors={bell.circuit.num_detectors} "
        f"parts={n_parts} x {args.shots_per_file} setup={time.perf_counter() - start:.1f}s",
        flush=True,
    )

    total_new = 0
    agree_new = 0.0
    for part in range(n_parts):
        dst = part_path(
            args.output_dir, distance=args.distance, p_bell=args.p_bell, q=q,
            p_data=p_data, seed=args.seed, part=part,
        )
        if dst.exists() and not args.overwrite and part_is_complete(dst, args.shots_per_file):
            print(f"skip (complete) {dst.name}", flush=True)
            continue
        if args.time_limit_sec is not None and time.perf_counter() - start > args.time_limit_sec:
            print(f"time budget reached after {part}/{n_parts} parts; resubmit to continue", flush=True)
            break
        t0 = time.perf_counter()
        info = generate_part(
            bell=bell,
            matching=matching,
            shots=args.shots_per_file,
            batch_size=args.batch_size,
            stim_seed=args.seed * 100_000 + part,
            dst=dst,
            metadata=metadata,
        )
        total_new += info["shots"]
        agree_new += info["agree_rate"] * info["shots"]
        print(
            f"wrote {dst.name} shots={info['shots']} agree_rate={info['agree_rate']:.5f} "
            f"({info['shots'] / (time.perf_counter() - t0):.0f} shots/s)",
            flush=True,
        )
    if total_new:
        print(f"overall agree_rate={agree_new / total_new:.5f} over {total_new} new shots", flush=True)
    print(f"done in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
