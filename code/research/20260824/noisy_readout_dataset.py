"""logical-|0> dataset whose FINAL round is noisy — and invisible to the gate.

Motivation
----------
Every earlier l0 dataset (20260521 and its descendants) is a *perfect-final*
experiment: the stored label is `1 iff MWPM on the perfect-final record decoded
Z_L correctly`. The shards also carry `y_real_correct`, decoded from the record
that keeps the final round's measurement faults -- but that label is IDENTICAL
to `y_correct` in all 1e8 shots at every distance, and it is identical for a
structural reason, not by luck:

  * the only mechanisms touching the final detector layer in
    `build_logical_zero_preparation` are the time=R measurement faults, which are
    plain vertical edges of the matching graph carrying `logical=False`;
  * flipping the endpoints of a logical=0 edge shifts BOTH parity sectors by the
    same amount -- measured directly: over 141 shots where the two records
    differ, `(dW_even - dW_odd)` took the single value 0.0 -- so the argmin, i.e.
    the predicted parity, cannot move.

So "make the final measurement round noisy" is a no-op in this construction. The
final detector layer is produced by a NOISELESS transversal data readout, and
that is what makes it perfect.

What this generator changes
---------------------------
It adds the missing physics: a data-error layer at readout time, R+1, with rate
`p_readout`. Those are `iter_spatial_faults(d, p_readout, time=R+1)` -- X errors
on data qubits at readout. They flip final-layer detectors only, and the ones on
the logical boundary flip Z_L itself, so they genuinely cause logical failures.
The matching graph includes them (the decoder knows the noise model; anything
else would measure decoder mismatch instead of the effect we want).

Invisibility comes for free from the existing training flags: the gate is trained
with `--drop-final-layer --drop-initial-layer`, so it never sees detector layer
R+1 where the readout errors live. It must certify a decode whose failure modes
are partly outside its input.

Nothing in `logical_0_preparation/` is modified: this file imports that module's
primitives (`iter_spatial_faults`, `iter_measurement_faults`, `_add_matching_edge`,
`PreparationCode`, `compute_complementary_gap`) and assembles one extra layer.

Storage schema matches what `neural_postselection/data.py` needs
(`syndromes_packed` + `syndromes_shape` + the target key), so the existing
train.py / model.py / eval drivers read it unchanged.

CLI:
    python noisy_readout_dataset.py OUT_DIR --distances 5,7,9 --shots 1000000 \
        --seed 1 [--p 0.02 --q 0.02 --p-readout 0.02] [--time-limit-sec 84600]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pymatching

L0 = str(Path(__file__).resolve().parents[1] / "logical_0_preparation")
if L0 not in sys.path:
    sys.path.insert(0, L0)

from logical_zero_surface_code import (  # noqa: E402
    PreparationCode,
    _add_matching_edge,
    compute_complementary_gap,
    iter_measurement_faults,
    iter_spatial_faults,
)

FILENAME = "d{d}_p{p}_q{q}_ro{ro}_ID{seed}.npz"


def build_noisy_readout_code(
    distance: int,
    rounds: int | None = None,
    p: float = 0.02,
    q: float = 0.02,
    p_readout: float = 0.02,
) -> tuple[PreparationCode, np.ndarray]:
    """`build_logical_zero_preparation` plus a data-error layer at readout time.

    Identical to the upstream builder for time = 1..R; the delta is the extra
    `iter_spatial_faults(..., time=R+1)` layer, whose mechanisms live entirely in
    the final detector layer and can flip the logical.

    Returns the code and a boolean mask marking which mechanisms are the new
    readout faults.
    """
    if distance < 3:
        raise ValueError("distance must be at least 3")
    if rounds is None:
        rounds = distance
    if rounds < 1:
        raise ValueError("rounds must be at least 1")

    num_checks = (distance - 1) * distance
    num_detectors = (rounds + 1) * num_checks
    logical_node = num_detectors
    matching = pymatching.Matching()
    mechanisms = []

    for t in range(1, rounds + 1):
        mechanisms.extend(iter_spatial_faults(distance, p, t, logical_boundary_node=True))
        mechanisms.extend(iter_measurement_faults(distance, q, t))

    # the delta: noisy transversal readout at time R+1 (final detector layer)
    n_before = len(mechanisms)
    mechanisms.extend(
        iter_spatial_faults(distance, p_readout, rounds + 1, logical_boundary_node=True)
    )
    readout_flags = np.zeros(len(mechanisms), dtype=bool)
    readout_flags[n_before:] = True

    for mechanism in mechanisms:
        _add_matching_edge(
            matching, mechanism.detectors, mechanism.probability, mechanism.logical,
            logical_node,
        )

    code = PreparationCode(
        distance=distance,
        rounds=rounds,
        num_checks=num_checks,
        num_detectors=num_detectors,
        logical_node=logical_node,
        matching=matching,
        mechanisms=tuple(mechanisms),
    )
    return code, readout_flags


def sample_shot(code, readout_flags, rng):
    """One shot: detector record, true logical parity, invisible-fault count."""
    syndrome = np.zeros(code.num_detectors, dtype=np.uint8)
    logical = 0
    n_readout = 0
    for mech, is_ro in zip(code.mechanisms, readout_flags):
        if rng.random() >= mech.probability:
            continue
        for det in mech.detectors:
            syndrome[det] ^= 1
        if mech.logical:
            logical ^= 1
        if is_ro:
            n_readout += 1
    return syndrome, logical, n_readout


def generate(distance, shots, p, q, p_readout, seed, out_dir, rounds=None):
    code, readout_flags = build_noisy_readout_code(distance, rounds, p, q, p_readout)
    rng = np.random.default_rng(seed * 1_000_003 + distance)
    R = code.rounds
    shape = (shots, R + 1, distance - 1, distance)

    syndromes = np.zeros((shots, code.num_detectors), dtype=np.uint8)
    y_correct = np.zeros(shots, dtype=np.uint8)
    actual_logical = np.zeros(shots, dtype=np.uint8)
    real_prediction = np.zeros(shots, dtype=np.uint8)
    real_weight = np.zeros(shots, dtype=np.float64)
    n_readout_faults = np.zeros(shots, dtype=np.uint8)

    t0 = time.perf_counter()
    for shot in range(shots):
        syndrome, logical, n_ro = sample_shot(code, readout_flags, rng)
        res = compute_complementary_gap(code, syndrome)
        pred = int(res["predicted_parity"])
        syndromes[shot] = syndrome
        actual_logical[shot] = logical
        real_prediction[shot] = pred
        y_correct[shot] = int(pred == logical)
        real_weight[shot] = min(float(res["w_even"]), float(res["w_odd"]))
        n_readout_faults[shot] = min(n_ro, 255)
    elapsed = time.perf_counter() - t0

    metadata = {
        "distance": distance,
        "rounds": R,
        "p": p,
        "q": q,
        "p_readout": p_readout,
        "shots": shots,
        "seed": seed,
        "input_shape": list(shape),
        "input_layout": "shots,time,rows,cols",
        "primary_label": "y_correct",
        "primary_label_definition": (
            "1 iff MWPM on the FULLY NOISY record (noisy readout included) "
            "predicts the sampled actual logical parity"
        ),
        "final_round_convention": (
            "NOT perfect: data-error layer at readout time R+1 with rate p_readout, "
            "living entirely in the final detector layer; the matching graph includes it"
        ),
        "invisibility": (
            "train with --drop-final-layer so the gate never sees detector layer R+1"
        ),
        "generator": "20260824/noisy_readout_dataset.py",
    }

    packed = np.packbits(syndromes.reshape(shots, -1), axis=1)
    name = FILENAME.format(d=distance, p=p, q=q, ro=p_readout, seed=seed)
    path = Path(out_dir) / name
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        syndromes_packed=packed,
        syndromes_shape=np.asarray(shape, dtype=np.int64),
        y_correct=y_correct,
        actual_logical=actual_logical,
        real_prediction=real_prediction,
        real_weight=real_weight,
        n_readout_faults=n_readout_faults,
        metadata_json=json.dumps(metadata, sort_keys=True),
    )
    os.replace(tmp, path)
    ler = 1.0 - float(y_correct.mean())
    print(
        f"d={distance} R={R} p={p} q={q} p_ro={p_readout} seed={seed}: "
        f"{shots} shots in {elapsed:.1f}s  LER={ler:.5f}  "
        f"mean readout faults/shot={float(n_readout_faults.mean()):.3f}  -> {path.name}",
        flush=True,
    )
    return path, ler


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out_dir")
    ap.add_argument("--distances", default="5,7,9")
    ap.add_argument("--shots", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-p", type=float, default=0.02)
    ap.add_argument("-q", type=float, default=0.02)
    ap.add_argument("--p-readout", type=float, default=0.02)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--time-limit-sec", type=float, default=84_600.0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    for d in [int(x) for x in args.distances.split(",") if x.strip()]:
        name = FILENAME.format(d=d, p=args.p, q=args.q, ro=args.p_readout, seed=args.seed)
        if (out / name).exists():
            print(f"skip d={d}: {name} already present", flush=True)
            continue
        if time.perf_counter() - start > args.time_limit_sec:
            print(f"time budget exhausted before d={d}; resubmit to resume", flush=True)
            break
        generate(d, args.shots, args.p, args.q, args.p_readout, args.seed, out, args.rounds)


if __name__ == "__main__":
    main()
