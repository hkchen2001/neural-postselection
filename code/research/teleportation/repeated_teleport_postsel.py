"""Bell-prep postselection for the repeated Knill Z-memory.

Combines `repeated_teleport.py` (N-round Knill teleportation with the
physical-Bell prep, MWPM-decoded, noisy destructive readout) with the
single-layer confidence gates of the logical_bell_stim postselection studies:
each fresh Bell pair (Q_r, P_r) is accepted or discarded based ONLY on its
visible prep layer -- the one stabilizer round measured right after the
physical Bell pairs are created.

Scores (per Bell pair, higher = cleaner):
  * NN gate  -- the 20260703 online confidence CNN (the model behind
    20260704/analysis/d_vs_offline_error.png). Its input `even1` is the
    cross-patch joint parity map S_Q xor S_P scattered on the (d+1)^2
    even-coordinate grid -- exactly the deterministic content of the pair's
    visible layer, in the format the gate was trained on (native point
    p_bell = q = 0.1, one stab round, DEPOLARIZE1 on the CX-target patch:
    the same physical process as this circuit's prep). Score = confidence
    logit (continuous).
  * count gate -- minus the number of fired joint parities (integer; the
    20260713 layer-0 baseline).

Postselection semantics: shots are sampled UNCONDITIONALLY; a shot is kept iff
every round's score passes its threshold. Because each pair's visible layer
depends only on that pair's own prep noise (generated in a fresh patch before
the pair touches the memory), this rejection sampling is statistically
identical to per-pair repeat-until-success. Thresholds are set post-hoc by
acceptance quantile, so per-shot scores are stored, not tallies.

The circuit builder below is a clone of
`repeated_teleport.build_repeated_teleport_z_memory` that additionally returns
the measurement-record indices of each round's Bell-prep syndrome layer (and
supports a test-only injected error). Clone fidelity is asserted in the
verification `__main__`: with no injection the circuit string is identical to
the original builder's.

Run the verification:
    conda run -n neural_qec python teleportation/repeated_teleport_postsel.py
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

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


@dataclass(frozen=True)
class PrepRecords:
    """Measurement-record bookkeeping for the Bell-prep visible layers."""

    n_teleport: int
    # (N, nchk) absolute record indices, measurement_qubits order:
    idx_q: np.ndarray  # round r's Q_r stab-round ancilla outcomes
    idx_p: np.ndarray  # round r's P_r stab-round ancilla outcomes
    # (nchk,) even-grid cell of each check, aligned with the index arrays:
    cell_y: np.ndarray
    cell_x: np.ndarray
    grid_size: int  # d + 1


def build_repeated_teleport_z_memory_records(
    *,
    distance: int,
    n_teleport: int,
    q: float = 0.0,
    p_bell: float = 0.0,
    p_idle: float = 0.0,
    q_ancilla: float | None = None,
    inject: list[tuple[str, int, int]] | None = None,
) -> tuple[stim.Circuit, PrepRecords]:
    """Clone of ``build_repeated_teleport_z_memory`` that also returns the
    record indices of every Bell-prep visible layer.

    ``inject`` (verification / response probing only) inserts deterministic
    errors, a list of (kind, r, i):
      ("data_x", r, i)  X_ERROR(1) on data qubit i of P_r, right after its
                        Bell prep (before the stab round);
      ("data_z", r, i)  Z_ERROR(1) at the same location;
      ("anc_q", r, c)   flips check c's ancilla outcome in Q_r's stab round
                        (X_ERROR(1) on that measurement qubit just before the
                        round; the patches are disjoint so both ancilla kinds
                        are inserted at the same point);
      ("anc_p", r, c)   same for P_r's stab round.
    With ``inject=None`` the circuit is line-identical to the original builder.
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

    qa = q if q_ancilla is None else q_ancilla
    off = build_rotated_memory(basis="z", distance=distance, rounds=1, q=0.0).num_qubits
    reset, body = _patch_circuit_parts(
        build_rotated_memory(basis="z", distance=distance, rounds=1, q=qa)
    )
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
            err = "Z_ERROR" if basis == "X" else "X_ERROR"
            lines.append(f"{err}({q}) " + " ".join(map(str, data(o))))
        lines.append(("MX " if basis == "X" else "M ") + " ".join(map(str, data(o))))
        for j in range(ndat):
            rc[(tag, j)] = nm[0] + j
        nm[0] += ndat

    if p_idle > 0.0:
        lines.append(f"DEPOLARIZE1({p_idle}) " + " ".join(map(str, data(P[0]))))
    stab(P[0], ("P", 0), body_mem)
    for r in range(1, N + 1):
        if p_idle > 0.0:
            lines.append(f"DEPOLARIZE1({p_idle}) " + " ".join(map(str, data(P[r - 1]))))
        lines.append("H " + " ".join(map(str, data(Q[r]))))
        cx = []
        for aa, bb in zip(data(Q[r]), data(P[r])):
            cx += [str(aa), str(bb)]
        lines.append("CX " + " ".join(cx))
        if p_bell > 0.0:
            lines.append(f"DEPOLARIZE1({p_bell}) " + " ".join(map(str, data(P[r]))))
        for kind, rr, ii in inject or ():
            if rr == r and kind in ("data_x", "data_z"):
                op = "X_ERROR" if kind == "data_x" else "Z_ERROR"
                lines.append(f"{op}(1) {data(P[r])[ii]}")
        lines.append("TICK")
        for kind, rr, ii in inject or ():
            if rr == r and kind in ("anc_q", "anc_p"):
                lines.append(f"X_ERROR(1) {mq[ii] + (Q[r] if kind == 'anc_q' else P[r])}")
        stab(Q[r], ("Q", r))
        stab(P[r], ("P", r))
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
        det.append(f"DETECTOR({x},{y},0) " + rec(rc[(("P", 0), qb)]))
        for r in range(1, N + 1):
            det.append(
                f"DETECTOR({x},{y},{4 * r - 3}) "
                + rec(rc[(("Q", r), qb)]) + " " + rec(rc[(("P", r), qb)])
            )
            det.append(
                f"DETECTOR({x},{y},{4 * r - 2}) "
                + " ".join(rec(rc[(("MZQ", r), j)]) for j in zsup[qb])
                + " " + rec(rc[(("Q", r), qb)]) + " " + rec(rc[(("P", r - 1), qb)])
            )
        det.append(
            f"DETECTOR({x},{y},{4 * N + 1}) "
            + " ".join(rec(rc[(("MZP", N), j)]) for j in zsup[qb])
            + " " + rec(rc[(("P", N), qb)])
        )
    lines += det

    obs = " ".join(rec(rc[(("MZP", N), di[qb])]) for qb in gz)
    for r in range(1, N + 1):
        obs += " " + " ".join(rec(rc[(("MZQ", r), di[qb])]) for qb in gz)
    lines.append("OBSERVABLE_INCLUDE(0) " + obs)

    circuit = stim.Circuit("\n".join(lines) + "\n")

    idx_q = np.array(
        [[rc[(("Q", r), qb)] for qb in mq] for r in range(1, N + 1)], dtype=np.int64
    )
    idx_p = np.array(
        [[rc[(("P", r), qb)] for qb in mq] for r in range(1, N + 1)], dtype=np.int64
    )
    # Even-grid cells, identical to offline/layout.py: check at Stim coords
    # (x, y) -> full-grid cell (y, x) -> even grid (y//2, x//2). All check
    # coordinates are even (asserted).
    ys, xs = [], []
    for qb in mq:
        cx_, cy_ = layout.qubit_coords[qb]
        if cx_ % 2 or cy_ % 2:
            raise ValueError(f"check qubit {qb} at odd coordinate ({cx_},{cy_})")
        ys.append(cy_ // 2)
        xs.append(cx_ // 2)
    prep = PrepRecords(
        n_teleport=N,
        idx_q=idx_q,
        idx_p=idx_p,
        cell_y=np.array(ys, dtype=np.int64),
        cell_x=np.array(xs, dtype=np.int64),
        grid_size=distance + 1,
    )
    return circuit, prep


# ---------------------------------------------------------------------------
# Visible-layer scores
# ---------------------------------------------------------------------------


def joint_parities(m: np.ndarray, prep: PrepRecords) -> np.ndarray:
    """Per-round cross-patch joint parities of the Bell-prep visible layer.

    m : bool (shots, num_measurements) raw measurement records.
    Returns bool (shots, N, nchk) -- S_Q xor S_P per check, both sectors.
    """
    return m[:, prep.idx_q] ^ m[:, prep.idx_p]


def count_scores(parities: np.ndarray) -> np.ndarray:
    """Count gate: number of fired joint parities per round (shots, N)."""
    return parities.sum(axis=2).astype(np.int32)


def even1_grids(parities: np.ndarray, prep: PrepRecords) -> np.ndarray:
    """Scatter joint parities into the even1 grid: (shots*N, 1, d+1, d+1) f32.

    Identical formatting to online/data.py's even1 (= even2 ch0): X and Z
    checks combined at their even-coordinate cells, zero elsewhere. Rounds are
    folded into the batch dimension, ordered shot-major (shot0 r1..rN, ...).
    """
    shots, n_rounds, _ = parities.shape
    g = prep.grid_size
    grid = np.zeros((shots * n_rounds, 1, g, g), dtype=np.float32)
    flat = parities.reshape(shots * n_rounds, -1)
    grid[:, 0, prep.cell_y, prep.cell_x] = flat
    return grid


def nn_scores(
    parities: np.ndarray,
    prep: PrepRecords,
    model,
    device,
    batch_size: int = 8192,
) -> np.ndarray:
    """NN gate: confidence logit of the online model per round (shots, N) f32."""
    import torch

    shots, n_rounds, _ = parities.shape
    grids = even1_grids(parities, prep)
    out = np.empty(grids.shape[0], dtype=np.float32)
    amp = torch.bfloat16 if device.type == "cuda" else None
    with torch.no_grad():
        for s in range(0, grids.shape[0], batch_size):
            x = torch.from_numpy(grids[s : s + batch_size]).to(device)
            x = x.contiguous(memory_format=torch.channels_last)
            if amp is not None:
                with torch.autocast(device_type=device.type, dtype=amp):
                    o = model(x)
            else:
                o = model(x)
            out[s : s + batch_size] = (
                o["confidence_logit"].float().cpu().numpy().astype(np.float32)
            )
    return out.reshape(shots, n_rounds)


def load_online_gate(checkpoint_path, device):
    """Load a 20260703-family online confidence gate (as 20260704 does)."""
    import torch

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pkg = os.path.join(repo, "logical_bell_stim")
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    from online.model import OnlineModelConfig, build_model  # noqa: PLC0415

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = OnlineModelConfig(**ckpt["model_config"])
    model = build_model(config).to(device)
    sd = ckpt.get("uncompiled_model_state_dict", ckpt["model_state_dict"])
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# Sample + decode
# ---------------------------------------------------------------------------


def sample_and_decode(
    circuit: stim.Circuit,
    prep: PrepRecords,
    shots: int,
    *,
    seed: int | None = None,
    matcher_circuit: stim.Circuit | None = None,
) -> dict[str, np.ndarray]:
    """Sample raw measurements, MWPM-decode every shot, compute count scores.

    ``matcher_circuit`` optionally supplies the circuit whose DEM builds the
    matching graph (default: ``circuit`` itself). Used by the injection tests:
    sample from a circuit with a deterministic injected error, decode with the
    nominal noise model -- the decoder never knows the actual error.

    Returns dict with:
      error     bool (shots,)      MWPM logical error per shot
      parities  bool (shots, N, nchk)
      count     int32 (shots, N)
    """
    import pymatching

    sampler = circuit.compile_sampler(seed=seed)
    m = sampler.sample(shots)
    conv = circuit.compile_m2d_converter()
    dets, obs = conv.convert(measurements=m, separate_observables=True)
    dem_circuit = circuit if matcher_circuit is None else matcher_circuit
    matcher = pymatching.Matching(dem_circuit.detector_error_model(decompose_errors=True))
    pred = matcher.decode_batch(dets)[:, 0].astype(bool)
    par = joint_parities(m, prep)
    return {
        "error": pred != obs[:, 0],
        "parities": par,
        "count": count_scores(par),
    }


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _verify() -> None:
    from repeated_teleport import build_repeated_teleport_z_memory  # noqa: PLC0415

    print("repeated_teleport_postsel -- verification")
    print("=" * 72)

    # 1) clone fidelity: identical circuit text for several parameter sets
    for kw in (
        dict(distance=3, n_teleport=2),
        dict(distance=5, n_teleport=3, q=0.01, p_bell=0.02, p_idle=0.005),
        dict(distance=3, n_teleport=1, q=0.01, p_bell=0.02, q_ancilla=0.0),
    ):
        orig = build_repeated_teleport_z_memory(**kw)
        clone, _ = build_repeated_teleport_z_memory_records(**kw)
        assert str(orig) == str(clone), f"clone differs from original for {kw}"
    print("clone == original builder (circuit text identical)      OK")

    # 2) p=0: deterministic, zero scores, zero LER, records well-formed
    d, N = 3, 2
    c0, prep = build_repeated_teleport_z_memory_records(distance=d, n_teleport=N)
    c0.detector_error_model(allow_gauge_detectors=False)
    r0 = sample_and_decode(c0, prep, 200, seed=7)
    assert not r0["parities"].any(), "noiseless joint parities fired"
    assert not r0["error"].any(), "noiseless logical error"
    assert prep.idx_q.shape == prep.idx_p.shape == (N, len(prep.cell_y))
    print("p=0: deterministic, all joint parities 0, LER=0          OK")

    # 3) injected single X on data qubit 0 of P_2: only round 2's parities
    # fire, at that qubit's adjacent Z-checks; decoder (built from the NOMINAL
    # small-noise circuit -- it never knows the injected error) absorbs, LER=0
    nominal, _ = build_repeated_teleport_z_memory_records(
        distance=d, n_teleport=N, q=1e-3, p_bell=1e-3, p_idle=1e-3
    )
    ci, prep_i = build_repeated_teleport_z_memory_records(
        distance=d, n_teleport=N, inject=[("data_x", 2, 0)]
    )
    ri = sample_and_decode(ci, prep_i, 100, seed=7, matcher_circuit=nominal)
    counts = ri["count"]
    assert (counts[:, 0] == 0).all(), "injection leaked into round 1"
    n_fired = counts[0, 1]
    assert (counts[:, 1] == n_fired).all() and 1 <= n_fired <= 2, (
        "data injection: expected 1-2 adjacent Z-checks fired, got "
        f"{sorted(set(counts[:, 1].tolist()))}"
    )
    assert not ri["error"].any(), "decoder failed to absorb single injected X"
    print(f"injected X on P_2 data: round-2 count={n_fired}, LER=0   OK")

    # 4) injected ancilla flip in Q_1's stab round: exactly 1 parity fires in
    # round 1, none in round 2, decoder absorbs
    ca, prep_a = build_repeated_teleport_z_memory_records(
        distance=d, n_teleport=N, inject=[("anc_q", 1, 0)]
    )
    ra = sample_and_decode(ca, prep_a, 100, seed=7, matcher_circuit=nominal)
    assert (ra["count"][:, 0] == 1).all() and (ra["count"][:, 1] == 0).all(), (
        "ancilla injection: expected exactly round-1 count=1"
    )
    assert not ra["error"].any(), "decoder failed to absorb ancilla flip"
    print("injected ancilla flip Q_1: round-1 count=1, LER=0        OK")

    # 5) noisy run: scores respond to noise; postselection at 50% lowers LER
    d, N = 3, 2
    cn, prep_n = build_repeated_teleport_z_memory_records(
        distance=d, n_teleport=N, q=0.02, p_bell=0.02, p_idle=0.02
    )
    rn = sample_and_decode(cn, prep_n, 200_000, seed=11)
    base = rn["error"].mean()
    thresh = np.quantile(rn["count"].ravel(), 0.5)
    keep = (rn["count"] <= thresh).all(axis=1)
    kept = rn["error"][keep].mean()
    print(
        f"count gate d={d} N={N} p=0.02: baseline LER={base:.4f}, "
        f"kept LER={kept:.4f} (accept {keep.mean():.2f}, thresh<={thresh:.0f})"
    )
    assert kept < base, "50% count postselection did not lower the LER"

    print("=" * 72)
    print("all checks passed")


if __name__ == "__main__":
    _verify()
