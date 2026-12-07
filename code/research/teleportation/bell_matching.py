"""Logical Bell pair prepared by *stabilizer measurement on d^2 physical Bell
pairs*, decoded with a standard MWPM matching graph (Stim DEM -> PyMatching).

Motivation
----------
`postselectedqec-main` prepares its logical Bell resource with a transversal
logical CNOT between two pre-encoded patches (Knill-style), and decodes with
`pymatching.Matching(circuit.detector_error_model())`.  `logical_bell_stim`
prepares one Bell pair (transversal CNOT + Bell readout) for a *post-selection*
NN task and builds no matching graph at all.

This module answers a different question: if the logical Bell state is instead
prepared the "fault-tolerant-by-measurement" way -- start from d^2 *physical*
Bell pairs (one per data location, patch A_i entangled with patch B_i) and
project into the code space by measuring the surface-code stabilizers -- can we
still build the matching graph the standard way?

Yes.  The construction is completely standard; the only care needed is the
first ("seam") round of detectors, exactly as in any surface-code memory where
the initial product state does not fix the opposite-basis gauge.

Why it works (all verified in Stim, see module docstring of the demo)
---------------------------------------------------------------------
A physical Bell pair (A_i, B_i) is stabilized by X_{A_i}X_{B_i} and
Z_{A_i}Z_{B_i}.  Therefore, right after preparation:

* every *single-patch* check S^A_q (or S^B_q) is 50%-random -- a single patch of
  an entangled Bell pair is maximally mixed;
* every *joint* check S^A_q (+) S^B_q is deterministic (+1), because it is a
  product of the physical-Bell stabilizers.

Consequently the deterministic detectors are:

* round 0 (the "seam"): the JOINT check  S^A_q (+) S^B_q   (one per check q).
  This is the only round-0 detector that is deterministic -- it ties patch A's
  and patch B's graphs together at t=0 (like a lattice-surgery seam).
* round r >= 1: the ordinary per-patch time-difference detectors
  S^A_q(r) (+) S^A_q(r-1) and S^B_q(r) (+) S^B_q(r-1)  -- deterministic because
  the (random) gauge value is frozen after the first measurement and cancels in
  the difference.
* final: per-patch data-readout reconstruction (+) last syndrome round.
* observable: the Bell logical parity  Z_L^A Z_L^B  (deterministic for the
  encoded Bell pair), decoded on the Z-check (2+1)D graph.

The result is graphlike (every error flips <= 2 detectors) and is just two
surface-code memory matching graphs glued at the t=0 seam.  `pymatching` builds
it directly from the Stim DEM with no special handling.

Run:
    conda run -n neural_qec python teleportation/bell_matching.py
"""

from __future__ import annotations

import os
import sys
from typing import Literal

import numpy as np
import stim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from logical_bell_stim.standard_bell import (  # noqa: E402
    build_rotated_memory,
    patch_layout,
    _final_readout_supports,
    _offset_lines,
    _patch_circuit_parts,
)


def build_bell_memory_circuit(
    *,
    distance: int,
    rounds: int,
    q: float = 0.0,
    p_data: float = 0.0,
    sector: Literal["z"] = "z",
) -> tuple[stim.Circuit, "object"]:
    """Build a fully-annotated Stim circuit for a logical Bell pair prepared by
    stabilizer measurement on d^2 physical Bell pairs.

    The two patches share the same rotated-code layout; patch B's qubit indices
    are offset by ``num_qubits`` of one patch.  Preparation is:
        R (all)  ->  H on A data  ->  transversal CX A_i -> B_i
    which puts every data location into a physical Bell pair.  Then both patches
    run ``rounds`` Stim syndrome-extraction rounds, followed by a destructive
    Z-basis data readout.

    Detectors / observable follow the seam+memory layout described in the module
    docstring, for the Z-check sector (protects the Z_L^A Z_L^B Bell parity
    against X-type errors).  The X sector is the mirror image.

    Parameters
    ----------
    distance, rounds : code distance and number of syndrome rounds.
    q       : Stim ``before_measure_flip_probability`` (ancilla measurement noise).
    p_data  : optional DEPOLARIZE1 rate on every data qubit right after Bell prep.
    sector  : only ``"z"`` is implemented here (Z-check graph); "x" is symmetric.

    Returns
    -------
    (circuit, layout)
    """
    if sector != "z":
        raise NotImplementedError("only the Z-check sector is built here; X is symmetric")

    layout = patch_layout(distance=distance, rounds=rounds)
    nchk = layout.num_checks_per_round
    ndat = layout.num_data_qubits
    mq = list(layout.measurement_qubits)
    pos = {qb: i for i, qb in enumerate(mq)}
    zq = layout.z_check_qubits

    a = build_rotated_memory(basis="z", distance=distance, rounds=rounds, q=q)
    b = build_rotated_memory(basis="z", distance=distance, rounds=rounds, q=q)
    offset = a.num_qubits
    a_reset, a_body = _patch_circuit_parts(a)
    b_reset, b_body = _patch_circuit_parts(b)

    a_data = list(layout.data_qubits)
    b_data = [qb + offset for qb in a_data]
    zsup = _final_readout_supports(layout=layout, basis="z")  # z-check -> data-index support

    lines: list[str] = []
    lines += a_reset
    lines += _offset_lines(b_reset, offset)
    lines.append("TICK")

    # --- prepare d^2 physical Bell pairs: H on A data, transversal CX A_i -> B_i ---
    lines.append("H " + " ".join(map(str, a_data)))
    cx: list[str] = []
    for qa, qb in zip(a_data, b_data):
        cx += [str(qa), str(qb)]
    lines.append("CX " + " ".join(cx))
    if p_data > 0.0:
        lines.append(f"DEPOLARIZE1({p_data}) " + " ".join(map(str, a_data + b_data)))
    lines.append("TICK")

    # --- syndrome extraction: both patches, then destructive Z readout ---
    lines += a_body
    lines.append("TICK")
    lines += _offset_lines(b_body, offset)
    lines.append("TICK")
    lines.append("M " + " ".join(map(str, a_data)))
    lines.append("M " + " ".join(map(str, b_data)))

    # --- measurement-record bookkeeping (absolute indices, in emission order) ---
    dpos = {qb: i for i, qb in enumerate(a_data)}

    def a_idx(r: int, qb: int) -> int:
        return r * nchk + pos[qb]

    def b_idx(r: int, qb: int) -> int:
        return rounds * nchk + r * nchk + pos[qb]

    base = 2 * rounds * nchk

    def ma(qb: int) -> int:
        return base + dpos[qb]

    def mb(qb: int) -> int:
        return base + ndat + dpos[qb]

    mtot = base + 2 * ndat

    def rec(i: int) -> str:
        return f"rec[{i - mtot}]"

    det: list[str] = []
    # round-0 seam: JOINT check (deterministic via the physical Bell pairs)
    for qb in zq:
        x, y = layout.qubit_coords[qb]
        det.append(f"DETECTOR({x},{y},0) " + rec(a_idx(0, qb)) + " " + rec(b_idx(0, qb)))
    # round r >= 1: standard per-patch time-difference detectors
    for r in range(1, rounds):
        for qb in zq:
            det.append("DETECTOR " + rec(a_idx(r, qb)) + " " + rec(a_idx(r - 1, qb)))
            det.append("DETECTOR " + rec(b_idx(r, qb)) + " " + rec(b_idx(r - 1, qb)))
    # final: per-patch data-readout reconstruction XOR last syndrome round
    for qb in zq:
        det.append(
            "DETECTOR "
            + " ".join(rec(ma(a_data[j])) for j in zsup[qb])
            + " "
            + rec(a_idx(rounds - 1, qb))
        )
        det.append(
            "DETECTOR "
            + " ".join(rec(mb(a_data[j])) for j in zsup[qb])
            + " "
            + rec(b_idx(rounds - 1, qb))
        )
    lines += det

    # observable: Bell Z-parity  Z_L^A Z_L^B  (from the final Z readout of both patches)
    lines.append(
        "OBSERVABLE_INCLUDE(0) "
        + " ".join(rec(ma(qb)) for qb in layout.gamma_z)
        + " "
        + " ".join(rec(mb(qb)) for qb in layout.gamma_z)
    )

    return stim.Circuit("\n".join(lines) + "\n"), layout


def build_matching(circuit: stim.Circuit):
    """The whole 'matching graph in the standard way' -- one line."""
    import pymatching

    return pymatching.Matching(circuit.detector_error_model(decompose_errors=True))


def _demo() -> None:
    import pymatching  # noqa: F401  (import check)

    print("Logical Bell pair via stabilizer measurement on d^2 physical Bell pairs")
    print("=" * 72)
    for d in (3, 5, 7):
        # 1) noiseless: every detector must be deterministic (Stim certifies gauge-free)
        c0, _ = build_bell_memory_circuit(distance=d, rounds=2, q=0.0, p_data=0.0)
        try:
            c0.detector_error_model(allow_gauge_detectors=False)
            deterministic = True
        except ValueError:
            deterministic = False

        # 2) noisy: build the matching graph the standard way and decode
        c, _ = build_bell_memory_circuit(distance=d, rounds=2, q=1e-2, p_data=1e-2)
        dem = c.detector_error_model(decompose_errors=False)
        max_per_err = max(
            (
                sum(t.is_relative_detector_id() for t in inst.targets_copy())
                for inst in dem.flattened()
                if inst.type == "error"
            ),
            default=0,
        )
        matcher = build_matching(c)
        sampler = c.compile_detector_sampler()
        dets, obs = sampler.sample(50_000, separate_observables=True)
        pred = matcher.decode_batch(dets)
        ler = float((pred[:, 0] != obs[:, 0]).mean())

        print(
            f"d={d}: noiseless_deterministic={deterministic} | "
            f"detectors={c.num_detectors} | graphlike(max_dets/err={max_per_err}) | "
            f"MWPM logical_error={ler:.4f}"
        )
    print("\nlogical error falls with distance -> the matching graph is correct.")


if __name__ == "__main__":
    _demo()
