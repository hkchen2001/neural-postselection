"""Generate offline logical Bell training data.

The saved primary input is the stabilizer-syndrome record

    raw_records = (final-round raw syndromes, final readout-derived syndromes)

and the primary target is the four-class logical discrepancy label

    label = 2 * ell_z + ell_x.

See ``logical_bell_stim.standard_bell`` for the explicit circuit convention.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import stim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from standard_bell import (  # noqa: E402
    normalize_frame_probs,
    patch_layout,
    sample_frame,
    sample_offline_shot,
)


def output_path(
    output_dir: Path,
    template: str,
    *,
    distance: int,
    p_bell: float,
    q: float,
    p_ro: float,
    shots: int,
    seed: int,
) -> Path:
    filename = Path(
        template.format(
            d=distance,
            distance=distance,
            p_bell=f"{p_bell:g}",
            q=f"{q:g}",
            p_ro=f"{p_ro:g}",
            shots=shots,
            seed=seed,
            format="npz",
        ),
    )
    return filename if filename.is_absolute() else output_dir / filename


def parse_frame_probs(text: str | None) -> dict[str, float] | None:
    if text is None:
        return None
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError("--frame-probs must have four comma-separated values: I,X,Y,Z")
    return dict(zip(("I", "X", "Y", "Z"), (float(p) for p in parts), strict=True))


def frame_sequence(
    *,
    shots: int,
    shots_per_frame: int | None,
    frame_probs: np.ndarray,
    rng: np.random.Generator,
) -> list[str]:
    if shots_per_frame is not None:
        if shots_per_frame <= 0:
            raise ValueError("--shots-per-frame must be positive")
        frames = ["I", "X", "Y", "Z"] * shots_per_frame
        rng.shuffle(frames)
        return frames
    return [sample_frame(rng, frame_probs) for _ in range(shots)]


def generate_dataset(
    *,
    distance: int,
    p_bell: float,
    q: float | None,
    rounds: int | None,
    shots: int,
    shots_per_frame: int | None,
    seed: int,
    output: Path,
    frame_probs_text: str | None,
    p_ro: float,
) -> None:
    if shots <= 0:
        raise ValueError("--shots must be positive")
    actual_q = p_bell if q is None else q
    actual_rounds = 1 if rounds is None else rounds
    actual_p_ro = p_ro
    if not (0.0 <= actual_p_ro <= 1.0):
        raise ValueError("--p-ro must be in [0, 1]")

    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    layout = patch_layout(distance=distance, rounds=actual_rounds)
    frame_probs = normalize_frame_probs(parse_frame_probs(frame_probs_text))
    frames = frame_sequence(
        shots=shots,
        shots_per_frame=shots_per_frame,
        frame_probs=frame_probs,
        rng=rng,
    )
    shots = len(frames)

    raw_records = np.empty((shots, layout.num_record_bits), dtype=np.bool_)
    structured_records = np.empty((shots, *layout.structured_record_shape), dtype=np.bool_)
    syndromes = np.empty((shots, layout.num_syndrome_bits), dtype=np.bool_)
    readout_syndromes = np.empty((shots, layout.num_syndrome_bits), dtype=np.bool_)
    input_frames = np.empty(shots, dtype=np.uint8)
    discrepancies = np.empty((shots, 2), dtype=np.uint8)
    labels = np.empty(shots, dtype=np.uint8)
    frame_to_int = {"I": 0, "X": 1, "Y": 2, "Z": 3}

    for shot, frame in enumerate(frames):
        sample = sample_offline_shot(
            distance=distance,
            rounds=actual_rounds,
            frame=frame,
            p_bell=p_bell,
            q=actual_q,
            readout_noise=actual_p_ro > 0.0,
            p_ro=actual_p_ro,
            rng=rng,
            stim_seed=int(rng.integers(0, 2**63 - 1)),
        )
        raw_records[shot] = sample["raw_records"]
        structured_records[shot] = sample["structured_records"]
        syndromes[shot] = sample["syndromes"]
        readout_syndromes[shot] = sample["readout_syndrome"]
        input_frames[shot] = frame_to_int[str(sample["input_frame"])]
        discrepancies[shot] = (int(sample["ell_z"]), int(sample["ell_x"]))
        labels[shot] = int(sample["label"])

    metadata = {
        "generator": "logical_bell_stim.offline.generate_offline_data",
        "stim_version": stim.__version__,
        "task": "logical_bell:frame_randomized_offline",
        "decoder_role": "offline stabilizer-syndrome logical discrepancy decoder",
        "distance": distance,
        "rounds": actual_rounds,
        "shots": shots,
        "seed": seed,
        "p_bell": p_bell,
        "q": actual_q,
        "readout_noise": actual_p_ro > 0.0,
        "readout_noise_source": (
            "manual final readout flips on branched TableauSimulator readouts, "
            "controlled only by p_ro"
        ),
        "p_ro": actual_p_ro,
        "frame_order": ["I", "X", "Y", "Z"],
        "frame_probabilities": frame_probs.tolist(),
        "shots_per_frame": shots_per_frame,
        "frame_counts": np.bincount(input_frames, minlength=4).astype(int).tolist(),
        "input_frame_definition": (
            "Intentionally randomized logical Pauli frame on patch B; not physical noise."
        ),
        "bell_noise_definition": (
            "Stim DEPOLARIZE1(p_bell) applied independently to each patch B "
            "data qubit before syndrome measurements. This samples I, X, Y, Z "
            "with probabilities [1-p_bell, p_bell/3, p_bell/3, p_bell/3]."
        ),
        "circuit_convention": (
            "Patch A uses Stim built-in surface_code:rotated_memory_x setup and "
            "syndrome schedule; patch B uses surface_code:rotated_memory_z. "
            "After reset, a first ideal transversal CNOT A->B prepares the "
            "encoded Bell resource. Then transversal F_in on B and independent "
            "single-qubit E_Bell on patch B data qubits are inserted before "
            "syndrome measurements. A second "
            "ideal transversal CNOT A->B is inserted after syndrome measurements "
            "and before final branched Z/X readout. Final data-readout noise is "
            "controlled only by p_ro; p_ro=0 gives noiseless final readout."
        ),
        "raw_record_content": (
            "concatenated [final measured syndrome round, final "
            "readout-derived stabilizer syndrome]"
        ),
        "structured_record_content": (
            "structured_records axes are [shot, layer, basis, y, x, patch]; "
            "layer 0 is the final measured syndrome round, layer 1 is the "
            "final readout-derived stabilizer syndrome; basis 0 is X, basis 1 "
            "is Z; patch 0 is A, patch 1 is B. Entries are placed at Stim "
            "rotated-code check coordinates. Both layers use the same "
            "rectangular X/Z check container. Layer 0 populates X and Z check "
            "entries on both patches. Layer 1 keeps the same container shape "
            "but only the Bell final-readout families are populated, each patch "
            "read in its own memory basis: patch A (memory_x) stores X-check "
            "entries and patch B (memory_z) stores Z-check entries; unused "
            "patch A Z-check and patch B X-check entries are zero. Raw "
            "data-qubit readouts are used only internally to compute this "
            "syndrome layer and the label."
        ),
        "structured_record_axes": ["shot", "layer", "basis", "y", "x", "patch"],
        "structured_record_layer_order": ["measured_syndrome", "readout_syndrome"],
        "structured_record_basis_order": ["X", "Z"],
        "structured_record_patch_order": ["A", "B"],
        "syndrome_content": (
            "final raw syndrome round from two Stim rotated patches, ordered "
            "[patch A check order, patch B check order]"
        ),
        "readout_syndrome_content": (
            "final readout-derived stabilizer syndrome packed in the same "
            "check order as syndromes: [patch A check order, patch B check "
            "order]. It uses Stim's final readout detector supports but does "
            "not include the previous measured check bit, so it is a "
            "stabilizer syndrome value rather than a detector event. In the "
            "structured tensor, only patch A X-check entries and patch B "
            "Z-check entries are populated in layer 1 (each patch's native basis)."
        ),
        "label_definition": "label = 2 * ell_z + ell_x",
        "discrepancy_definition": (
            "ell_z = Z_readout(gamma_Z_B after tCNOT) xor Z_in(F_in); "
            "ell_x = X_readout(gamma_X_A after tCNOT) xor X_in(F_in)"
        ),
        "frame_reference_bits": {
            "I": [0, 0],
            "X": [1, 0],
            "Y": [1, 1],
            "Z": [0, 1],
        },
        "stored_arrays": [
            "raw_records",
            "structured_records",
            "syndromes",
            "readout_syndrome",
            "input_frame",
            "logical_discrepancy",
            "label",
            "metadata_json",
        ],
        "raw_records_shape": list(raw_records.shape),
        "structured_records_shape": list(structured_records.shape),
        "syndromes_shape": list(syndromes.shape),
        "readout_syndrome_shape": list(readout_syndromes.shape),
        "num_patch_data_qubits": layout.num_data_qubits,
        "num_total_data_qubits": 2 * layout.num_data_qubits,
        "num_checks_per_patch_per_round": layout.num_checks_per_round,
        "num_syndrome_bits": layout.num_syndrome_bits,
        "num_readout_bits": layout.num_readout_bits,
        "num_record_bits": layout.num_record_bits,
        "primary_input": "structured_records",
        "flat_input": "raw_records",
        "primary_label": "label",
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        raw_records=raw_records,
        structured_records=structured_records,
        syndromes=syndromes,
        readout_syndrome=readout_syndromes,
        input_frame=input_frames,
        logical_discrepancy=discrepancies,
        label=labels,
        metadata_json=np.array(json.dumps(metadata, sort_keys=True)),
    )
    counts = np.bincount(labels, minlength=4)
    frame_counts = np.bincount(input_frames, minlength=4)
    print(f"wrote {output}")
    print(f"raw_records shape: {raw_records.shape}")
    print(f"structured_records shape: {structured_records.shape}")
    print(f"input_frame counts [I, X, Y, Z]: {frame_counts.tolist()}")
    print(f"label counts: {counts.tolist()}")
    print(f"elapsed: {time.perf_counter() - start:.3f}s")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate offline stabilizer-syndrome logical Bell discrepancy data.",
    )
    parser.add_argument("-d", "--distance", type=int, required=True)
    parser.add_argument("--p-bell", type=float, required=True)
    parser.add_argument("-r", "--rounds", type=int, default=None, help="default: 1")
    parser.add_argument(
        "-q",
        type=float,
        default=None,
        help="syndrome measurement flip rate; defaults to p_bell",
    )
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument(
        "--shots-per-frame",
        type=int,
        default=None,
        help="generate exactly this many shots for each input frame I,X,Y,Z",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--frame-probs",
        default=None,
        help="comma-separated I,X,Y,Z probabilities; default is uniform",
    )
    parser.add_argument(
        "--p-ro",
        type=float,
        default=0.0,
        help="final data readout flip rate; default 0 gives noiseless final readout",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        "--output",
        type=Path,
        default=Path("logical_bell_stim/offline/data"),
    )
    parser.add_argument(
        "--filename-template",
        default="bell_offline_d{d}_pbell{p_bell}_q{q}_pro{p_ro}_shots{shots}_seed{seed}.{format}",
    )
    args = parser.parse_args()
    total_shots = 4 * args.shots_per_frame if args.shots_per_frame is not None else args.shots

    generate_dataset(
        distance=args.distance,
        p_bell=args.p_bell,
        q=args.q,
        rounds=args.rounds,
        shots=total_shots,
        shots_per_frame=args.shots_per_frame,
        seed=args.seed,
        output=output_path(
            args.output_dir,
            args.filename_template,
            distance=args.distance,
            p_bell=args.p_bell,
            q=args.p_bell if args.q is None else args.q,
            p_ro=args.p_ro,
            shots=total_shots,
            seed=args.seed,
        ),
        frame_probs_text=args.frame_probs,
        p_ro=args.p_ro,
    )


if __name__ == "__main__":
    main()
