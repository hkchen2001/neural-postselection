"""Generate neural-postselection datasets from logical_zero_surface_code.py.

Each sample stores the real noisy detector syndrome as the model input and uses
perfect-final decoding correctness as the primary confidence label.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PARENT = Path(__file__).resolve().parents[1]
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

from logical_zero_surface_code import (  # noqa: E402
    build_free_top_matching,
    build_logical_zero_preparation,
    compute_complementary_gap,
    free_top_four_sector_mwpm,
)
from ea_final_detectors import FinalDetectorEA  # noqa: E402


def sample_syndromes(code, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
    """Sample real and perfect-final detector syndromes from one built code."""

    real = np.zeros(code.num_detectors, dtype=np.uint8)
    perfect_final = np.zeros(code.num_detectors, dtype=np.uint8)
    actual_logical = 0
    final_start = code.rounds * code.num_checks

    for mechanism in code.mechanisms:
        if rng.random() >= mechanism.probability:
            continue

        for detector in mechanism.detectors:
            real[detector] ^= 1

        is_final_measurement_fault = (
            len(mechanism.detectors) == 2
            and min(mechanism.detectors) < final_start
            and max(mechanism.detectors) >= final_start
            and not mechanism.logical
        )
        if not is_final_measurement_fault:
            for detector in mechanism.detectors:
                perfect_final[detector] ^= 1

        if mechanism.logical:
            actual_logical ^= 1

    return real, perfect_final, actual_logical


def syndrome_tensor(code, syndrome: np.ndarray) -> np.ndarray:
    return np.asarray(syndrome, dtype=np.uint8).reshape(
        code.rounds + 1,
        code.distance - 1,
        code.distance,
    )


def parse_distances(text: str) -> list[int]:
    distances = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not distances:
        raise ValueError("at least one distance is required")
    return distances


def filename_from_template(
    distance: int,
    p: float,
    q: float,
    shots: int,
    seed: int,
    output_format: str,
    template: str,
) -> Path:
    suffix = "npz" if output_format == "npz" else "jsonl"
    return Path(
        template.format(
            distance=distance,
            d=distance,
            p=f"{p:g}",
            q=f"{q:g}",
            shots=shots,
            seed=seed,
            format=suffix,
            suffix=suffix,
        ),
    )


def output_path_for_distance(
    output_dir: Path,
    filename_template: str,
    *,
    distance: int,
    p: float,
    q: float,
    shots: int,
    seed: int,
    output_format: str,
) -> Path:
    filename = filename_from_template(
        distance,
        p,
        q,
        shots,
        seed,
        output_format,
        filename_template,
    )
    if filename.is_absolute():
        return filename
    return output_dir / filename


def write_jsonl(
    output: Path,
    metadata: dict,
    arrays: dict[str, np.ndarray],
    *,
    include_ea_gap: bool,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as handle:
        handle.write(
            json.dumps(
                {"record_type": "metadata", "metadata": metadata},
                separators=(",", ":"),
            )
            + "\n",
        )

        shots = int(metadata["shots"])
        for shot in range(shots):
            record = {
                "record_type": "sample",
                "index": shot,
                "syndrome": arrays["syndromes"][shot].tolist(),
                "perfect_final_syndrome": arrays["perfect_final_syndromes"][shot].tolist(),
                "y_correct": int(arrays["y_correct"][shot]),
                "y_real_correct": int(arrays["y_real_correct"][shot]),
                "actual_logical": int(arrays["actual_logical"][shot]),
                "perfect_final_prediction": int(arrays["perfect_final_prediction"][shot]),
                "real_prediction": int(arrays["real_prediction"][shot]),
                "perfect_final_weight": float(arrays["perfect_final_weight"][shot]),
                "real_weight": float(arrays["real_weight"][shot]),
            }
            if include_ea_gap:
                record.update(
                    {
                        "ea_w_hard": float(arrays["ea_w_hard"][shot]),
                        "ea_w_free_top": float(arrays["ea_w_free_top"][shot]),
                        "ea_gap": float(arrays["ea_gap"][shot]),
                        "ea_gens": int(arrays["ea_gens"][shot]),
                    },
                )
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")


def generate_dataset(
    *,
    distance: int,
    p: float,
    q: float,
    shots: int,
    seed: int,
    output: Path,
    output_format: str,
    rounds: int | None = None,
    include_ea_gap: bool = False,
    n_pop: int = 200,
    n_elite: int | None = None,
    g_max: int = 100,
    t_stall: int = 30,
    progress_every: int = 100,
) -> None:
    start_time = time.perf_counter()
    code = build_logical_zero_preparation(
        distance=distance,
        rounds=rounds,
        p=p,
        q=q,
        add_logical_node=True,
    )
    actual_rounds = code.rounds
    rng = np.random.default_rng(seed)

    syndromes = np.zeros(
        (shots, actual_rounds + 1, distance - 1, distance),
        dtype=np.uint8,
    )
    perfect_final_syndromes = np.zeros_like(syndromes)
    y_correct = np.zeros(shots, dtype=np.uint8)
    y_real_correct = np.zeros(shots, dtype=np.uint8)
    actual_logical = np.zeros(shots, dtype=np.uint8)
    perfect_final_prediction = np.zeros(shots, dtype=np.uint8)
    real_prediction = np.zeros(shots, dtype=np.uint8)
    perfect_final_weight = np.zeros(shots, dtype=np.float64)
    real_weight = np.zeros(shots, dtype=np.float64)

    if include_ea_gap:
        free_top = build_free_top_matching(distance, rounds, p, q)
    else:
        free_top = None

    if include_ea_gap:
        if n_elite is None:
            n_elite = min(40, n_pop)
        ea_w_hard = np.zeros(shots, dtype=np.float64)
        ea_w_free_top = np.zeros(shots, dtype=np.float64)
        ea_gap = np.zeros(shots, dtype=np.float64)
        ea_gens = np.zeros(shots, dtype=np.int64)
    else:
        ea_w_hard = None
        ea_w_free_top = None
        ea_gap = None
        ea_gens = None

    for shot in range(shots):
        shot_start = time.perf_counter()
        real, perfect_final, logical = sample_syndromes(code, rng)
        real_result = compute_complementary_gap(code, real)
        perfect_final_result = compute_complementary_gap(code, perfect_final)
        real_pred = int(real_result["predicted_parity"])
        perfect_pred = int(perfect_final_result["predicted_parity"])

        syndromes[shot] = syndrome_tensor(code, real)
        perfect_final_syndromes[shot] = syndrome_tensor(code, perfect_final)
        actual_logical[shot] = logical
        real_prediction[shot] = real_pred
        perfect_final_prediction[shot] = perfect_pred
        y_real_correct[shot] = int(real_pred == logical)
        y_correct[shot] = int(perfect_pred == logical)
        real_weight[shot] = min(float(real_result["w_even"]), float(real_result["w_odd"]))
        perfect_final_weight[shot] = min(
            float(perfect_final_result["w_even"]),
            float(perfect_final_result["w_odd"]),
        )

        if include_ea_gap:
            if free_top is None:
                raise RuntimeError("free-top matching was not built")
            free_top_result = free_top_four_sector_mwpm(free_top, real)
            free = max(
                float(free_top_result["logical0_weight"]),
                float(free_top_result["logical1_weight"]),
            )

        if include_ea_gap:
            ea = FinalDetectorEA(
                code=code,
                base_syndrome=real,
                n_pop=n_pop,
                n_elite=n_elite,
                g_max=g_max,
                t_stall=t_stall,
                seed=seed + shot,
            )
            _, hard, history = ea.run(verbose=False)
            ea_w_hard[shot] = hard
            ea_w_free_top[shot] = free
            ea_gap[shot] = hard - free
            ea_gens[shot] = len(history) - 1
        if progress_every > 0 and (
            (shot + 1) % progress_every == 0 or shot + 1 == shots
        ):
            elapsed = time.perf_counter() - start_time
            per_sample = elapsed / (shot + 1)
            remaining = per_sample * (shots - shot - 1)
            print(
                f"d={distance} sample {shot + 1}/{shots} "
                f"last={time.perf_counter() - shot_start:.3f}s "
                f"avg={per_sample:.3f}s eta={remaining:.1f}s",
                flush=True,
            )

    metadata = {
        "distance": distance,
        "rounds": actual_rounds,
        "p": p,
        "q": q,
        "shots": shots,
        "seed": seed,
        "format": output_format,
        "input_shape": list(syndromes.shape),
        "input_layout": "shots,time,rows,cols",
        "primary_label": "y_correct",
        "primary_label_definition": (
            "1 iff perfect-final decoding predicts sampled actual logical parity"
        ),
        "perfect_final_convention": (
            "same sampled faults as real syndrome, except q=0 on final vertical "
            "measurement-fault layer"
        ),
        "include_ea_gap": include_ea_gap,
        "ea_label": "ea_gap" if include_ea_gap else None,
        "ea_n_pop": n_pop if include_ea_gap else None,
        "ea_n_elite": n_elite if include_ea_gap else None,
        "ea_g_max": g_max if include_ea_gap else None,
        "ea_t_stall": t_stall if include_ea_gap else None,
    }

    arrays = {
        "syndromes": syndromes,
        "perfect_final_syndromes": perfect_final_syndromes,
        "y_correct": y_correct,
        "y_real_correct": y_real_correct,
        "actual_logical": actual_logical,
        "perfect_final_prediction": perfect_final_prediction,
        "real_prediction": real_prediction,
        "perfect_final_weight": perfect_final_weight,
        "real_weight": real_weight,
        "metadata_json": np.array(json.dumps(metadata, sort_keys=True)),
    }
    if include_ea_gap:
        arrays["ea_w_hard"] = ea_w_hard
        arrays["ea_w_free_top"] = ea_w_free_top
        arrays["ea_gap"] = ea_gap
        arrays["ea_gens"] = ea_gens

    if output_format == "npz":
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output, **arrays)
    elif output_format == "jsonl":
        write_jsonl(output, metadata, arrays, include_ea_gap=include_ea_gap)
    else:
        raise ValueError(f"unsupported output format: {output_format}")

    print(f"wrote {output}")
    print(f"syndromes shape: {syndromes.shape}")
    print(f"elapsed: {time.perf_counter() - start_time:.3f}s")
    print(f"y_correct mean: {float(y_correct.mean()):.6g}")
    print(f"y_real_correct mean: {float(y_real_correct.mean()):.6g}")
    if include_ea_gap:
        print(f"ea_gap mean: {float(ea_gap.mean()):.6g}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate data for neural postselection.",
    )
    parser.add_argument(
        "-d",
        "--distances",
        "--distance",
        default="5,7,9,11,13,15",
        help="comma-separated distances; one .npz file is written per distance",
    )
    parser.add_argument("-r", "--rounds", type=int, default=None)
    parser.add_argument("-p", type=float, default=0.02, help="data fault rate")
    parser.add_argument("-q", type=float, default=0.02, help="measurement fault rate")
    parser.add_argument("--shots", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "-o",
        "--output-dir",
        "--output",
        type=Path,
        default=Path("neural_postselection/data"),
        help="directory for generated files",
    )
    parser.add_argument(
        "--filename-template",
        default="d{d}_p{p}_q{q}_shots{shots}_seed{seed}.{format}",
        help=(
            "filename template; available fields: {d}, {distance}, {p}, {q}, "
            "{shots}, {seed}, {format}"
        ),
    )
    parser.add_argument(
        "--format",
        choices=("jsonl", "npz"),
        default="npz",
        help="output file format; jsonl writes one JSON object per line",
    )
    parser.add_argument(
        "--include-ea-gap",
        action="store_true",
        help="also store EA-estimated Gp labels",
    )
    parser.add_argument("--n-pop", type=int, default=200)
    parser.add_argument("--n-elite", type=int, default=None)
    parser.add_argument("--g-max", type=int, default=100)
    parser.add_argument("--t-stall", type=int, default=30)
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()

    if args.shots <= 0:
        raise ValueError("--shots must be positive")
    distances = parse_distances(args.distances)
    q = args.q

    for distance in distances:
        output = output_path_for_distance(
            args.output_dir,
            args.filename_template,
            distance=distance,
            p=args.p,
            q=q,
            shots=args.shots,
            seed=args.seed,
            output_format=args.format,
        )
        generate_dataset(
            distance=distance,
            rounds=args.rounds,
            p=args.p,
            q=q,
            shots=args.shots,
            seed=args.seed,
            output=output,
            output_format=args.format,
            include_ea_gap=args.include_ea_gap,
            n_pop=args.n_pop,
            n_elite=args.n_elite,
            g_max=args.g_max,
            t_stall=args.t_stall,
            progress_every=args.progress_every,
        )


if __name__ == "__main__":
    main()
