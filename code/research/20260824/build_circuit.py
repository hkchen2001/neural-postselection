"""Stim circuit for the logical-|0> unrotated surface code with a NOISY readout.

Phenomenological noise, identical in structure to the matching graph that
`logical_0_preparation/logical_zero_surface_code.py` builds by hand:

  * R = d rounds. Before each round, every data qubit takes an X error with
    probability p; every Z-check measurement flips with probability q.
  * Detector layer t (t = 1..R) is the difference of consecutive check
    outcomes, so a data error at time t flips exactly layer t, and a
    measurement fault at round t flips layers t and t+1 (a vertical edge).
  * After the last round, every data qubit takes an X error with probability
    `p_readout`, then the data qubits are measured NOISELESSLY. Detector layer
    R+1 compares those to round R, so the readout errors live entirely in the
    final detector layer -- and the ones on the logical boundary flip Z_L.

Setting p_readout = 0 reproduces the perfect-readout convention of the
20260521 dataset.

The qubit/check incidence and the Z_L support are taken from the project's own
`iter_spatial_faults`, so the geometry is the upstream one by construction
rather than by reimplementation: mechanism i of one spatial layer is data qubit
i, its `detectors` are the checks that qubit touches, and `logical=True` marks
membership in the Z_L support. Nothing in logical_0_preparation/ is modified.
"""
from __future__ import annotations
from pathlib import Path

import sys

import stim

L0 = str(Path(__file__).resolve().parents[1] / "logical_0_preparation")
if L0 not in sys.path:
    sys.path.insert(0, L0)

from logical_zero_surface_code import iter_spatial_faults  # noqa: E402


def code_layout(distance: int):
    """(checks_of_qubit, logical_support, num_checks) from the upstream builder."""
    mechs = list(iter_spatial_faults(distance, 0.5, 1, logical_boundary_node=True))
    num_checks = (distance - 1) * distance
    checks_of_qubit = [tuple(int(x) for x in m.detectors) for m in mechs]
    logical_support = [i for i, m in enumerate(mechs) if m.logical]
    for checks in checks_of_qubit:
        assert all(0 <= c < num_checks for c in checks), "time=1 detectors are check ids"
    return checks_of_qubit, logical_support, num_checks


def build_circuit(distance: int, rounds: int | None = None, p: float = 0.02,
                  q: float = 0.02, p_readout: float = 0.02) -> stim.Circuit:
    if rounds is None:
        rounds = distance
    checks_of_qubit, logical_support, num_checks = code_layout(distance)
    n_data = len(checks_of_qubit)
    qubits_of_check = [[] for _ in range(num_checks)]
    for qi, checks in enumerate(checks_of_qubit):
        for c in checks:
            qubits_of_check[c].append(qi)

    circ = stim.Circuit()
    circ.append("R", range(n_data))

    for t in range(1, rounds + 1):
        if p > 0:
            circ.append("X_ERROR", range(n_data), p)
        for c in range(num_checks):
            targets = []
            for j, qi in enumerate(qubits_of_check[c]):
                if j:
                    targets.append(stim.target_combiner())
                targets.append(stim.target_z(qi))
            circ.append("MPP", targets, q)
        # detector layer t: round 1 is absolute (|0> makes it deterministic),
        # later rounds are differences against the same check one round earlier
        for c in range(num_checks):
            here = -(num_checks - c)
            if t == 1:
                circ.append("DETECTOR", [stim.target_rec(here)])
            else:
                circ.append("DETECTOR",
                            [stim.target_rec(here), stim.target_rec(here - num_checks)])

    # noisy transversal readout, then a noiseless data measurement
    if p_readout > 0:
        circ.append("X_ERROR", range(n_data), p_readout)
    circ.append("M", range(n_data))

    # detector layer R+1: each check rebuilt from the data measurements
    for c in range(num_checks):
        recs = [stim.target_rec(-(n_data - qi)) for qi in qubits_of_check[c]]
        recs.append(stim.target_rec(-(n_data + num_checks - c)))
        circ.append("DETECTOR", recs)

    circ.append("OBSERVABLE_INCLUDE",
                [stim.target_rec(-(n_data - qi)) for qi in logical_support], 0)
    return circ


def detector_shape(distance: int, rounds: int | None = None):
    if rounds is None:
        rounds = distance
    return (rounds + 1, distance - 1, distance)
