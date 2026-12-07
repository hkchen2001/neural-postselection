"""Repeated Knill Z-memory: teleport a logical |0>_L through a chain of Bell
pairs, with the Bell resource prepared the `logical_bell_stim` way (d^2 physical
Bell pairs + stabilizer measurement), decoded with a standard MWPM matching
graph (`Stim DEM -> PyMatching`).

Noise model (three physical channels, all independent)
------------------------------------------------------
* q       : imperfect SYNDROME MEASUREMENT -- ancilla measurement flips in every
            stabilizer round (Stim before_measure_flip), and the teleport Bell
            measurements (basis-appropriate flip: Z_ERROR before MX, X_ERROR
            before M).
* p_bell  : imperfect PHYSICAL BELL-STATE INITIALIZATION -- DEPOLARIZE1 on the
            freshly-prepared Bell-pair data (this is `logical_bell_stim`'s E_Bell).
* p_idle  : IDLE on the memory patch during the finite interval BETWEEN two
            teleportations.  Applied to the live state-carrying patch P_{r-1}
            just before teleportation r; nothing else touches that patch between
            the idle and the teleport CX, so it is exactly "idle on the memory
            patch just before teleportation."

Bell prep and the teleport gates are treated as fast: their only noise is the
q measurement flips and p_bell init error above.

Geometry (N teleportations)
---------------------------
State flows P0 -> P1 -> ... -> PN.  Round r uses a fresh Bell pair (Q_r, P_r):

    P0:  |0>_L                                            (encode by stab round)
    round r = 1..N:
        idle p_idle on P_{r-1}                            # the interval
        H Q_r ; CX Q_r_i -> P_r_i ; DEPOLARIZE1(p_bell) P_r   # physical Bell pair
        stab round on Q_r and on P_r                     # project -> logical Bell pair
        CX(P_{r-1}_i -> Q_r_i) ; MX(P_{r-1}) ; M(Q_r)    # transversal Bell measurement -> teleport
    M(P_N)                                               # final readout

Detectors (Z sector), per Z-check q -- identical scheme to the single-round
`knill_z_memory.py`, chained over rounds:
    anchor        Dz(P0)
    per round r:  Bell seam   Q_r,z (+) P_r,z
                  teleport link  MZ(Q_r)|_q (+) Q_r,z (+) P_{r-1},z
    final         MZ(P_N)|_q (+) P_N,z
Observable: teleported Z_L = Z_L(P_N) (+) XOR_r Z_L(Q_r)  (byproduct-corrected).

Verified: noiseless -> deterministic; graphlike (<=2 detectors/error); each of
q/p_bell/p_idle moves the logical error; error falls with distance and grows
with N.

Run:
    conda run -n neural_qec python teleportation/repeated_teleport.py
"""

from __future__ import annotations

import os
import sys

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


def build_repeated_teleport_z_memory(
    *,
    distance: int,
    n_teleport: int,
    q: float = 0.0,
    p_bell: float = 0.0,
    p_idle: float = 0.0,
    q_ancilla: float | None = None,
) -> stim.Circuit:
    """Build the repeated Knill Z-memory circuit (annotated for MWPM).

    Parameters
    ----------
    distance   : code distance (odd).
    n_teleport : number of teleportation rounds N.
    q          : syndrome-measurement flip probability.
    p_bell     : physical Bell-state init depolarizing rate.
    p_idle     : idle depolarizing rate on the memory patch per interval.
    """
    layout = patch_layout(distance=distance, rounds=1)
    nchk = layout.num_checks_per_round
    ndat = layout.num_data_qubits
    mq = list(layout.measurement_qubits)
    a = list(layout.data_qubits)
    di = {qb: i for i, qb in enumerate(a)}
    zq = layout.z_check_qubits
    gz = layout.gamma_z
    zsup = _final_readout_supports(layout=layout, basis="z")

    # q_ancilla: measurement-flip on the stabilizer-round ANCILLAS (time-like error).
    # q: measurement-flip on the destructive data readouts (bit-flip + perfect
    # measurement, i.e. a space-like/data error). Default q_ancilla = q.
    qa = q if q_ancilla is None else q_ancilla
    off = build_rotated_memory(basis="z", distance=distance, rounds=1, q=0.0).num_qubits
    reset, body = _patch_circuit_parts(
        build_rotated_memory(basis="z", distance=distance, rounds=1, q=qa)
    )
    # P0 is the Z-MEMORY initialization (it holds the logical state), NOT a
    # postselectable Bell resource -- so its encoding syndrome always uses the
    # physical rate q, even when the Bell-prep stab rounds are idealized (q_ancilla=0).
    _, body_mem = _patch_circuit_parts(
        build_rotated_memory(basis="z", distance=distance, rounds=1, q=q)
    )
    N = n_teleport
    P = [k * off for k in range(0, 2 * N + 1, 2)]           # P0..PN
    Q = [None] + [k * off for k in range(1, 2 * N + 1, 2)]  # Q1..QN

    def data(o: int) -> list[int]:
        return [x + o for x in a]

    lines: list[str] = []
    nm = [0]
    rc: dict = {}

    for o in P + [o for o in Q if o is not None]:
        lines += _offset_lines(reset, o)
    lines.append("TICK")

    def stab(o: int, tag, body_lines=None) -> None:
        lines.extend(_offset_lines(body if body_lines is None else body_lines, o))
        for i, qb in enumerate(mq):
            rc[(tag, qb)] = nm[0] + i
        nm[0] += nchk
        lines.append("TICK")

    def meas(o: int, tag, basis: str) -> None:
        if q > 0.0:
            err = "Z_ERROR" if basis == "X" else "X_ERROR"   # basis-appropriate measurement flip
            lines.append(f"{err}({q}) " + " ".join(map(str, data(o))))
        lines.append(("MX " if basis == "X" else "M ") + " ".join(map(str, data(o))))
        for j in range(ndat):
            rc[(tag, j)] = nm[0] + j
        nm[0] += ndat

    if p_idle > 0.0:  # initial idle: P0 idles before its FIRST (encoding) syndrome round
        lines.append(f"DEPOLARIZE1({p_idle}) " + " ".join(map(str, data(P[0]))))
    stab(P[0], ("P", 0), body_mem)  # encode P0 = |0>_L with physical q (Z-memory, not idealized)
    for r in range(1, N + 1):
        if p_idle > 0.0:  # idle on the memory patch, just before teleportation r
            lines.append(f"DEPOLARIZE1({p_idle}) " + " ".join(map(str, data(P[r - 1]))))
        # fast physical Bell pair on (Q_r, P_r)
        lines.append("H " + " ".join(map(str, data(Q[r]))))
        cx = []
        for aa, bb in zip(data(Q[r]), data(P[r])):
            cx += [str(aa), str(bb)]
        lines.append("CX " + " ".join(cx))
        if p_bell > 0.0:
            lines.append(f"DEPOLARIZE1({p_bell}) " + " ".join(map(str, data(P[r]))))
        lines.append("TICK")
        stab(Q[r], ("Q", r))
        stab(P[r], ("P", r))
        # fast transversal Bell measurement -> teleport P_{r-1} to P_r
        cx2 = []
        for aa, bb in zip(data(P[r - 1]), data(Q[r])):
            cx2 += [str(aa), str(bb)]
        lines.append("CX " + " ".join(cx2))
        lines.append("TICK")
        meas(P[r - 1], ("MXP", r - 1), "X")
        meas(Q[r], ("MZQ", r), "Z")
    meas(P[N], ("MZP", N), "Z")

    mtot = nm[0]

    def rec(i: int) -> str:
        return f"rec[{i - mtot}]"

    det: list[str] = []
    for qb in zq:
        x, y = layout.qubit_coords[qb]
        det.append(f"DETECTOR({x},{y},0) " + rec(rc[(("P", 0), qb)]))                 # anchor
        for r in range(1, N + 1):
            det.append(
                f"DETECTOR({x},{y},{4 * r - 3}) "
                + rec(rc[(("Q", r), qb)]) + " " + rec(rc[(("P", r), qb)])
            )                                                                          # Bell seam r
            det.append(
                f"DETECTOR({x},{y},{4 * r - 2}) "
                + " ".join(rec(rc[(("MZQ", r), j)]) for j in zsup[qb])
                + " " + rec(rc[(("Q", r), qb)]) + " " + rec(rc[(("P", r - 1), qb)])
            )                                                                          # teleport link r
        det.append(
            f"DETECTOR({x},{y},{4 * N + 1}) "
            + " ".join(rec(rc[(("MZP", N), j)]) for j in zsup[qb])
            + " " + rec(rc[(("P", N), qb)])
        )                                                                              # final readout
    lines += det

    obs = " ".join(rec(rc[(("MZP", N), di[qb])]) for qb in gz)
    for r in range(1, N + 1):
        obs += " " + " ".join(rec(rc[(("MZQ", r), di[qb])]) for qb in gz)
    lines.append("OBSERVABLE_INCLUDE(0) " + obs)

    return stim.Circuit("\n".join(lines) + "\n")


def build_matching(circuit: stim.Circuit):
    import pymatching

    return pymatching.Matching(circuit.detector_error_model(decompose_errors=True))


def _ler(circuit: stim.Circuit, shots: int = 50_000) -> float:
    matcher = build_matching(circuit)
    dets, obs = circuit.compile_detector_sampler().sample(shots, separate_observables=True)
    return float((matcher.decode_batch(dets)[:, 0] != obs[:, 0]).mean())


def _demo() -> None:
    import pymatching  # noqa: F401

    print("Repeated Knill Z-memory (physical-Bell prep) -- three noise channels")
    print("=" * 72)
    c0 = build_repeated_teleport_z_memory(distance=3, n_teleport=2)
    try:
        c0.detector_error_model(allow_gauge_detectors=False)
        print("noiseless: deterministic (gauge-free)  OK\n")
    except ValueError:
        print("noiseless: NON-deterministic  FAIL\n")

    print("d=3, N=2 -- each channel alone at rate 0.01:")
    for name, kw in [
        ("q", {"q": 1e-2}),
        ("p_bell", {"p_bell": 1e-2}),
        ("p_idle", {"p_idle": 1e-2}),
        ("all three", {"q": 1e-2, "p_bell": 1e-2, "p_idle": 1e-2}),
    ]:
        c = build_repeated_teleport_z_memory(distance=3, n_teleport=2, **kw)
        print(f"  {name:10s}: logical_error={_ler(c):.4f}")

    print("\nq=p_bell=p_idle=0.005, N=2 -- distance suppression:")
    for d in (3, 5, 7):
        c = build_repeated_teleport_z_memory(distance=d, n_teleport=2, q=5e-3, p_bell=5e-3, p_idle=5e-3)
        print(f"  d={d}: logical_error={_ler(c):.4f}")

    print("\nd=3, q=p_bell=p_idle=0.005 -- growth with number of teleportations N:")
    for n in (1, 2, 4, 8):
        c = build_repeated_teleport_z_memory(distance=3, n_teleport=n, q=5e-3, p_bell=5e-3, p_idle=5e-3)
        print(f"  N={n}: logical_error={_ler(c):.4f}")


if __name__ == "__main__":
    _demo()
