"""Bell-STATE fidelity under single-visible-layer postselection (2D, MWPM).

The pure "Bell state itself" version of the 20260720 teleportation study: no
teleport rounds, no readout noise -- just the logical Bell prep of the 2D
single-layer experiments (``standard_bell.build_bell_circuit``: physical Bell
pairs via transversal CX of |+>_L x |0>_L, DEPOLARIZE1(p_bell) on the CX-target
patch, ONE noisy stabilizer round, post-syndrome tCNOT) followed by PERFECT
native-basis readout of both patches (A in X, B in Z). The two logical
observables X_L(A) and Z_L(B) are decoded jointly by MWPM on the circuit's own
DEM; a shot's "Bell error" is a mistake in either sector, so the kept-shot
error rate is the (Pauli-twirled) logical Bell-state infidelity.

The visible layer -- the measured stabilizer round, whose deterministic content
is the cross-patch joint parities S_A xor S_B -- is scored by the SAME two
gates as 20260720 (the 20260703 online NN confidence logit on the even1 grid,
and the fired-joint-parity count), reusing those helpers verbatim via a
1-round ``PrepRecords``.

Detector structure (all deterministic at p=0, no gauge):
  * layer 0: joint parities S_A(c) xor S_B(c), BOTH sectors (n_checks);
  * layer 1: per check c, the perfect native-basis readout syndrome (patch A's
    X-checks from the X readout, patch B's Z-checks from the Z readout -- each
    trivially 0 at p=0 after the tCNOT undo, see the basis note in
    ``standard_bell.sample_offline_shot``) XORed with the same check's layer-0
    joint parity, so the DEM stays graphlike (see comment at the detector
    construction).
Observables: OBSERVABLE 0 = X_L(A) from the X readout, OBSERVABLE 1 = Z_L(B)
from the Z readout (frame "I": both deterministic at p=0).

Run the verification:
    conda run -n neural_qec python teleportation/bell_state_postsel.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
import stim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from logical_bell_stim.standard_bell import (  # noqa: E402
    _final_readout_supports,
    build_bell_circuit,
    patch_layout,
)
from repeated_teleport_postsel import PrepRecords  # noqa: E402


def build_bell_state_circuit_records(
    *,
    distance: int,
    q: float = 0.0,
    p_bell: float = 0.0,
    inject: list[tuple[str, int]] | None = None,
) -> tuple[stim.Circuit, PrepRecords]:
    """Single-layer Bell prep + perfect two-basis readout, with prep records.

    ``inject`` (verification only) inserts deterministic errors, a list of
    (kind, i):
      ("data_x", i) X_ERROR(1) on data qubit i of patch B right after the
                    Bell pairing (before the stab round);
      ("data_z", i) Z_ERROR(1) at the same location;
      ("anc_a", c)  flips check c's ancilla outcome in patch A's stab round;
      ("anc_b", c)  same for patch B.
    With ``inject=None`` the prep is line-identical to ``build_bell_circuit``.
    """
    prep_circuit, layout = build_bell_circuit(
        distance=distance, rounds=1, q=q, frame="I", p_bell=p_bell
    )
    nchk = layout.num_checks_per_round
    ndat = layout.num_data_qubits
    mq = list(layout.measurement_qubits)
    a = list(layout.data_qubits)
    di = {qb: i for i, qb in enumerate(a)}
    offset = max(layout.qubit_coords) + 1
    xsup = _final_readout_supports(layout=layout, basis="x")
    zsup = _final_readout_supports(layout=layout, basis="z")

    lines = str(prep_circuit).splitlines()
    if inject:
        # All injections go right after the pairing CX (before either patch's
        # stab round); the patches are disjoint, so an ancilla flip inserted
        # here sits untouched until its own patch's round measures it.
        out: list[str] = []
        seen_pairing_cx = False
        for line in lines:
            out.append(line)
            if line.startswith("CX ") and not seen_pairing_cx:
                seen_pairing_cx = True
                for kind, i in inject:
                    if kind in ("data_x", "data_z"):
                        op = "X_ERROR" if kind == "data_x" else "Z_ERROR"
                        out.append(f"{op}(1) {a[i] + offset}")
                    elif kind == "anc_a":
                        out.append(f"X_ERROR(1) {mq[i]}")
                    elif kind == "anc_b":
                        out.append(f"X_ERROR(1) {mq[i] + offset}")
                    else:
                        raise ValueError(f"unknown inject kind {kind}")
        lines = out

    # perfect readout: A in its native X basis, B in its native Z basis
    lines.append("TICK")
    lines.append("MX " + " ".join(str(qb) for qb in a))
    lines.append("M " + " ".join(str(qb + offset) for qb in a))

    # record bookkeeping: [A stabs (nchk), B stabs (nchk), MX A (ndat), M B (ndat)]
    mtot = 2 * nchk + 2 * ndat

    def rec(i: int) -> str:
        return f"rec[{i - mtot}]"

    rc_a = {qb: i for i, qb in enumerate(mq)}
    rc_b = {qb: nchk + i for i, qb in enumerate(mq)}
    rx = {j: 2 * nchk + j for j in range(ndat)}
    rz = {j: 2 * nchk + ndat + j for j in range(ndat)}

    det: list[str] = []
    for qb in mq:
        x, y = layout.qubit_coords[qb]
        det.append(f"DETECTOR({x},{y},0) " + rec(rc_a[qb]) + " " + rec(rc_b[qb]))
    # Layer-1 detectors fold the same check's joint parity into the readout
    # syndrome. With perfect readout a data error always fires its joint-layer
    # pair AND its readout-recon pair, which as separate detector layers is a
    # 4-symptom hyperedge with no graphlike decomposition (no readout-only
    # errors exist to anchor it). XORing the layers makes data errors pure
    # layer-0 pairs and ancilla flips vertical (layer-0, layer-1) edges --
    # everything graphlike, readout information retained.
    for qb in layout.x_check_qubits:
        x, y = layout.qubit_coords[qb]
        det.append(
            f"DETECTOR({x},{y},1) "
            + " ".join(rec(rx[j]) for j in xsup[qb])
            + " " + rec(rc_a[qb]) + " " + rec(rc_b[qb])
        )
    for qb in layout.z_check_qubits:
        x, y = layout.qubit_coords[qb]
        det.append(
            f"DETECTOR({x},{y},1) "
            + " ".join(rec(rz[j]) for j in zsup[qb])
            + " " + rec(rc_a[qb]) + " " + rec(rc_b[qb])
        )
    lines += det
    lines.append(
        "OBSERVABLE_INCLUDE(0) " + " ".join(rec(rx[di[qb]]) for qb in layout.gamma_x)
    )
    lines.append(
        "OBSERVABLE_INCLUDE(1) " + " ".join(rec(rz[di[qb]]) for qb in layout.gamma_z)
    )
    circuit = stim.Circuit("\n".join(lines) + "\n")

    ys, xs = [], []
    for qb in mq:
        cx_, cy_ = layout.qubit_coords[qb]
        if cx_ % 2 or cy_ % 2:
            raise ValueError(f"check qubit {qb} at odd coordinate ({cx_},{cy_})")
        ys.append(cy_ // 2)
        xs.append(cx_ // 2)
    prep = PrepRecords(
        n_teleport=1,
        idx_q=np.array([[rc_a[qb] for qb in mq]], dtype=np.int64),
        idx_p=np.array([[rc_b[qb] for qb in mq]], dtype=np.int64),
        cell_y=np.array(ys, dtype=np.int64),
        cell_x=np.array(xs, dtype=np.int64),
        grid_size=distance + 1,
    )
    return circuit, prep


def sample_and_decode(
    circuit: stim.Circuit,
    prep: PrepRecords,
    shots: int,
    *,
    seed: int | None = None,
    matcher_circuit: stim.Circuit | None = None,
) -> dict[str, np.ndarray]:
    """Sample, MWPM-decode both observables, compute visible-layer scores.

    Returns dict with:
      error_x   bool (shots,)  X_L(A) decoded wrong
      error_z   bool (shots,)  Z_L(B) decoded wrong
      error     bool (shots,)  either sector wrong (Bell error)
      parities  bool (shots, 1, nchk)
      count     int32 (shots, 1)
    """
    import pymatching

    from repeated_teleport_postsel import count_scores, joint_parities

    sampler = circuit.compile_sampler(seed=seed)
    m = sampler.sample(shots)
    conv = circuit.compile_m2d_converter()
    dets, obs = conv.convert(measurements=m, separate_observables=True)
    dem_circuit = circuit if matcher_circuit is None else matcher_circuit
    matcher = pymatching.Matching(dem_circuit.detector_error_model(decompose_errors=True))
    pred = matcher.decode_batch(dets).astype(bool)
    err_x = pred[:, 0] != obs[:, 0]
    err_z = pred[:, 1] != obs[:, 1]
    par = joint_parities(m, prep)
    return {
        "error_x": err_x,
        "error_z": err_z,
        "error": err_x | err_z,
        "parities": par,
        "count": count_scores(par),
    }


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _verify() -> None:
    print("bell_state_postsel -- verification")
    print("=" * 72)

    # 1) prep prefix is line-identical to build_bell_circuit (no injection)
    d = 3
    c, prep = build_bell_state_circuit_records(distance=d, q=0.01, p_bell=0.02)
    ref, layout = build_bell_circuit(distance=d, rounds=1, q=0.01, frame="I", p_bell=0.02)
    ref_lines = str(ref).splitlines()
    assert str(c).splitlines()[: len(ref_lines)] == ref_lines, "prep prefix differs"
    print("prep prefix == build_bell_circuit (line-identical)       OK")

    # 2) p=0: gauge-free DEM, deterministic detectors, zero scores, zero LER
    c0, prep0 = build_bell_state_circuit_records(distance=d)
    c0.detector_error_model(allow_gauge_detectors=False)
    r0 = sample_and_decode(c0, prep0, 200, seed=7)
    d0, _ = c0.compile_m2d_converter().convert(
        measurements=c0.compile_sampler(seed=7).sample(200), separate_observables=True
    )
    assert not d0.any(), "noiseless detectors fired (incl. readout layer)"
    assert not r0["parities"].any(), "noiseless joint parities fired"
    assert not r0["error"].any(), "noiseless Bell error"
    print("p=0: gauge-free, all detectors 0, LER=0                  OK")

    # 3) injected single X on B data 0: fires that qubit's adjacent Z joint
    # parities AND the matching Z-readout detectors of B; decoder (nominal
    # small-noise DEM, blind to the injection) absorbs it in both sectors
    nominal, _ = build_bell_state_circuit_records(distance=d, q=1e-3, p_bell=1e-3)
    ci, prep_i = build_bell_state_circuit_records(distance=d, inject=[("data_x", 0)])
    ri = sample_and_decode(ci, prep_i, 100, seed=7, matcher_circuit=nominal)
    n_fired = ri["count"][0, 0]
    assert (ri["count"][:, 0] == n_fired).all() and 1 <= n_fired <= 2, (
        f"data X injection: expected 1-2 adjacent Z joint parities, got {n_fired}"
    )
    assert not ri["error"].any(), "decoder failed to absorb injected data X"
    # Z injection dually: fires X-sector joint parities, absorbed
    cz, prep_z = build_bell_state_circuit_records(distance=d, inject=[("data_z", 0)])
    rz_ = sample_and_decode(cz, prep_z, 100, seed=7, matcher_circuit=nominal)
    nz = rz_["count"][0, 0]
    assert (rz_["count"][:, 0] == nz).all() and 1 <= nz <= 2, (
        f"data Z injection: expected 1-2 adjacent X joint parities, got {nz}"
    )
    assert not rz_["error"].any(), "decoder failed to absorb injected data Z"
    print(f"injected data X/Z on B: count={n_fired}/{nz}, LER=0      OK")

    # 4) injected ancilla flip (each patch): exactly one joint parity fires,
    # readout layer silent, decoder absorbs
    for kind in ("anc_a", "anc_b"):
        ca, prep_a = build_bell_state_circuit_records(distance=d, inject=[(kind, 0)])
        ra = sample_and_decode(ca, prep_a, 100, seed=7, matcher_circuit=nominal)
        assert (ra["count"][:, 0] == 1).all(), f"{kind}: expected count=1"
        assert not ra["error"].any(), f"decoder failed to absorb {kind} flip"
    print("injected ancilla flips A/B: count=1, LER=0               OK")

    # 5) noisy run: 50% count postselection lowers the Bell error
    cn, prep_n = build_bell_state_circuit_records(distance=d, q=0.02, p_bell=0.02)
    rn = sample_and_decode(cn, prep_n, 500_000, seed=11)
    base = rn["error"].mean()
    rng = np.random.default_rng(0)
    jit = rn["count"].astype(np.float64) + rng.random(rn["count"].shape)
    keep = (jit <= np.quantile(jit.ravel(), 0.5)).all(axis=1)
    kept = rn["error"][keep].mean()
    print(
        f"count gate d={d} p=0.02: baseline={base:.5f} kept={kept:.5f} "
        f"(accept {keep.mean():.2f})"
    )
    assert kept < base, "50% count postselection did not lower the Bell error"

    print("=" * 72)
    print("all checks passed")


if __name__ == "__main__":
    _verify()
