"""Pooled two-stage Bell-prep postselection for the repeated Knill Z-memory.

Solves the exponential cost of one-pass rejection sampling (keeping a shot
requires all N Bell pairs to pass, so a fraction acceptance^N survives -- at
50%/pair and N ~ d that is 2^-d). The factorization that justified rejection
sampling is used constructively instead:

  Stage 1 (per pair, cost 1/acceptance -- never 2^-N):
    Sample a Bell pair's prep noise CLASSICALLY: DEPOLARIZE1(p_bell) Paulis on
    the fresh pair's data qubits + Bernoulli(q_anc) flips on both patches'
    stab-round ancillas (the complete pair-local noise of the circuit; nothing
    else touches the visible layer -- leak-checked below). Compute the visible
    joint parities through the linear GF(2) response map, score with the gate
    (NN logit or parity count), keep accepted realizations.

  Stage 2 (assembly, no per-shot circuits):
    Sample the REST circuit -- the full teleportation chain with pair-prep
    noise off (p_bell=0, q_ancilla=0) but P0 encoding, memory idle and all
    destructive-readout noise live -- with Stim's detector sampler. Every
    error location's effect on (detectors, observable) is a fixed XOR vector
    (Clifford linearity), probed once per (round, location) via deterministic
    single-error circuits. A shot = dets_rest XOR the responses of N accepted
    stage-1 patterns, decoded by the NOMINAL full-noise MWPM matcher (the
    decoder stays blind to the patterns and to postselection).

The product law (accepted prep)^N x (rest noise) equals the conditional law
that one-pass rejection converges to, because per-pair acceptance events are
independent of each other and of the rest of the circuit.

Verification (`__main__`): probe sanity, multi-error linearity vs directly
injected circuits, rest-circuit leak check, and distribution equivalence to
the one-pass pipeline (accept-all AND a hard count cut), see `_verify`.

Run:
    conda run -n neural_qec python teleportation/pooled_teleport_postsel.py
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np
import stim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from repeated_teleport_postsel import (  # noqa: E402
    PrepRecords,
    build_repeated_teleport_z_memory_records,
    joint_parities,
)


@dataclass
class Responses:
    """XOR response of (visible parities, detectors, observable) to each
    pair-local error location. Parity responses are round-independent (same
    layout every round); detector/observable responses are per round (boundary
    effects at the chain ends make them non-translation-invariant)."""

    n_teleport: int
    n_data: int
    n_checks: int
    n_det: int
    # visible-parity responses, probed at round 1:
    vx: np.ndarray   # (ndat, nchk)  X on pair data -> joint parities
    vz: np.ndarray   # (ndat, nchk)  Z on pair data -> joint parities
    # detector responses, per round r (0-indexed r-1):
    rx: np.ndarray   # (N, ndat, ndet)
    rz: np.ndarray   # (N, ndat, ndet)
    aq: np.ndarray   # (N, nchk, ndet)  Q_r ancilla flip
    ap: np.ndarray   # (N, nchk, ndet)  P_r ancilla flip
    # observable responses:
    ox: np.ndarray   # (N, ndat)
    oz: np.ndarray   # (N, ndat)
    oaq: np.ndarray  # (N, nchk)
    oap: np.ndarray  # (N, nchk)


def probe_responses(distance: int, n_teleport: int) -> tuple[Responses, PrepRecords]:
    """Probe every pair-local error location with a deterministic single-error
    circuit at p=0 and record its (parity, detector, observable) response."""
    base, prep = build_repeated_teleport_z_memory_records(
        distance=distance, n_teleport=n_teleport
    )
    ndat = int(np.max(prep.idx_p) + 1)  # placeholder; replaced below
    # real sizes from the layout bookkeeping:
    nchk = prep.idx_q.shape[1]
    n_det = base.num_detectors
    # number of data qubits: probe from the builder's layout via a cheap import
    from logical_bell_stim.standard_bell import patch_layout  # noqa: PLC0415

    ndat = patch_layout(distance=distance, rounds=1).num_data_qubits

    N = n_teleport
    vx = np.zeros((ndat, nchk), dtype=bool)
    vz = np.zeros((ndat, nchk), dtype=bool)
    rx = np.zeros((N, ndat, n_det), dtype=bool)
    rz = np.zeros((N, ndat, n_det), dtype=bool)
    aq = np.zeros((N, nchk, n_det), dtype=bool)
    ap = np.zeros((N, nchk, n_det), dtype=bool)
    ox = np.zeros((N, ndat), dtype=bool)
    oz = np.zeros((N, ndat), dtype=bool)
    oaq = np.zeros((N, nchk), dtype=bool)
    oap = np.zeros((N, nchk), dtype=bool)

    def probe(kind: str, r: int, i: int):
        c, pr = build_repeated_teleport_z_memory_records(
            distance=distance, n_teleport=n_teleport, inject=[(kind, r, i)]
        )
        dets, obs = c.compile_detector_sampler().sample(1, separate_observables=True)
        m = c.compile_sampler().sample(1)
        par = joint_parities(m, pr)[0]  # (N, nchk)
        return par, dets[0], bool(obs[0, 0])

    for r in range(1, N + 1):
        for i in range(ndat):
            par, det, ob = probe("data_x", r, i)
            rx[r - 1, i], ox[r - 1, i] = det, ob
            if r == 1:
                vx[i] = par[0]
            par_z, det_z, ob_z = probe("data_z", r, i)
            rz[r - 1, i], oz[r - 1, i] = det_z, ob_z
            if r == 1:
                vz[i] = par_z[0]
        for c_ in range(nchk):
            par, det, ob = probe("anc_q", r, c_)
            aq[r - 1, c_], oaq[r - 1, c_] = det, ob
            par_p, det_p, ob_p = probe("anc_p", r, c_)
            ap[r - 1, c_], oap[r - 1, c_] = det_p, ob_p
            if r == 1:
                exp = np.zeros(nchk, dtype=bool); exp[c_] = True
                if not (np.array_equal(par[0], exp) and np.array_equal(par_p[0], exp)):
                    raise AssertionError(f"ancilla parity response not one-hot at check {c_}")

    resp = Responses(
        n_teleport=N, n_data=ndat, n_checks=nchk, n_det=n_det,
        vx=vx, vz=vz, rx=rx, rz=rz, aq=aq, ap=ap,
        ox=ox, oz=oz, oaq=oaq, oap=oap,
    )
    return resp, prep


# ---------------------------------------------------------------------------
# Stage 1: classical pair-noise sampling + visible layer
# ---------------------------------------------------------------------------


@dataclass
class Patterns:
    """K sampled pair-prep noise realizations (component indicator form)."""

    has_x: np.ndarray  # (K, ndat) bool -- Pauli has an X component (X or Y)
    has_z: np.ndarray  # (K, ndat) bool -- Pauli has a Z component (Z or Y)
    anc_q: np.ndarray  # (K, nchk) bool
    anc_p: np.ndarray  # (K, nchk) bool


def sample_patterns(
    k: int, *, n_data: int, n_checks: int, p_bell: float, q_anc: float,
    rng: np.random.Generator,
) -> Patterns:
    hit = rng.random((k, n_data)) < p_bell
    which = rng.integers(1, 4, size=(k, n_data))  # 1=X, 2=Z, 3=Y
    return Patterns(
        has_x=hit & ((which == 1) | (which == 3)),
        has_z=hit & ((which == 2) | (which == 3)),
        anc_q=rng.random((k, n_checks)) < q_anc,
        anc_p=rng.random((k, n_checks)) < q_anc,
    )


def pattern_parities(p: Patterns, resp: Responses) -> np.ndarray:
    """Visible joint parities of each pattern: (K, nchk) bool."""
    acc = (p.has_x.astype(np.uint8) @ resp.vx.astype(np.uint8)
           + p.has_z.astype(np.uint8) @ resp.vz.astype(np.uint8)
           + p.anc_q.astype(np.uint8) + p.anc_p.astype(np.uint8))
    return (acc % 2).astype(bool)


def pattern_dets_obs(
    p: Patterns, resp: Responses, r: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Detector/observable response of each pattern used at round r (1-based)."""
    j = r - 1
    acc = (p.has_x.astype(np.float32) @ resp.rx[j].astype(np.float32)
           + p.has_z.astype(np.float32) @ resp.rz[j].astype(np.float32)
           + p.anc_q.astype(np.float32) @ resp.aq[j].astype(np.float32)
           + p.anc_p.astype(np.float32) @ resp.ap[j].astype(np.float32))
    dets = (acc.astype(np.int64) % 2).astype(bool)
    ob = (p.has_x @ resp.ox[j].astype(np.int64)
          + p.has_z @ resp.oz[j].astype(np.int64)
          + p.anc_q @ resp.oaq[j].astype(np.int64)
          + p.anc_p @ resp.oap[j].astype(np.int64)) % 2
    return dets, ob.astype(bool)


def select(p: Patterns, mask: np.ndarray) -> Patterns:
    return Patterns(
        has_x=p.has_x[mask], has_z=p.has_z[mask],
        anc_q=p.anc_q[mask], anc_p=p.anc_p[mask],
    )


def concat(ps: list[Patterns]) -> Patterns:
    return Patterns(
        has_x=np.concatenate([x.has_x for x in ps]),
        has_z=np.concatenate([x.has_z for x in ps]),
        anc_q=np.concatenate([x.anc_q for x in ps]),
        anc_p=np.concatenate([x.anc_p for x in ps]),
    )


# ---------------------------------------------------------------------------
# Stage 2: rest circuit + assembly
# ---------------------------------------------------------------------------


def build_rest_circuit(
    *, distance: int, n_teleport: int, q: float, p_idle: float,
) -> stim.Circuit:
    """The teleportation circuit with pair-prep noise OFF (p_bell=0,
    q_ancilla=0) and everything else live: P0 encoding at q, memory idle,
    teleport + final destructive readout flips at q."""
    c, _ = build_repeated_teleport_z_memory_records(
        distance=distance, n_teleport=n_teleport,
        q=q, p_bell=0.0, p_idle=p_idle, q_ancilla=0.0,
    )
    return c


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _verify() -> None:
    import pymatching

    from repeated_teleport_postsel import sample_and_decode

    print("pooled_teleport_postsel -- verification")
    print("=" * 72)
    d, N = 3, 2
    resp, prep = probe_responses(d, N)
    print(f"probed d={d} N={N}: ndat={resp.n_data} nchk={resp.n_checks} ndet={resp.n_det}")
    print("ancilla parity responses one-hot                          OK")

    # 1) parity response weights: X on data fires 1-2 Z-checks (+0 X-checks),
    # Z fires 1-2 X-checks; Z errors have NO detector/observable response
    # (Z-sector circuit)
    wx = resp.vx.sum(axis=1)
    wz = resp.vz.sum(axis=1)
    assert set(wx.tolist()) <= {1, 2} and set(wz.tolist()) <= {1, 2}
    assert not resp.rz.any() and not resp.oz.any(), "Z data errors should be invisible to the Z sector"
    print("parity response weights 1-2; Z errors Z-sector-invisible  OK")

    # 2) multi-error linearity: random multi-location injections, assembled
    # response == directly injected circuit (p=0)
    rng = np.random.default_rng(0)
    base, _ = build_repeated_teleport_z_memory_records(distance=d, n_teleport=N)
    dets0, obs0 = base.compile_detector_sampler().sample(1, separate_observables=True)
    assert not dets0.any() and not obs0.any()
    kinds = ["data_x", "data_z", "anc_q", "anc_p"]
    for trial in range(8):
        n_err = rng.integers(2, 6)
        inj = []
        for _ in range(n_err):
            kind = kinds[rng.integers(0, 4)]
            r = int(rng.integers(1, N + 1))
            i = int(rng.integers(0, resp.n_data if kind.startswith("data") else resp.n_checks))
            inj.append((kind, r, i))
        ci, pri = build_repeated_teleport_z_memory_records(
            distance=d, n_teleport=N, inject=inj
        )
        dets_direct, obs_direct = ci.compile_detector_sampler().sample(
            1, separate_observables=True
        )
        # assemble from single responses (duplicate injections XOR out, as in GF2)
        det_acc = np.zeros(resp.n_det, dtype=np.int64)
        ob_acc = 0
        for kind, r, i in inj:
            j = r - 1
            if kind == "data_x":
                det_acc += resp.rx[j, i]; ob_acc += resp.ox[j, i]
            elif kind == "data_z":
                det_acc += resp.rz[j, i]; ob_acc += resp.oz[j, i]
            elif kind == "anc_q":
                det_acc += resp.aq[j, i]; ob_acc += resp.oaq[j, i]
            else:
                det_acc += resp.ap[j, i]; ob_acc += resp.oap[j, i]
        assert np.array_equal(det_acc % 2 == 1, dets_direct[0]), f"linearity dets trial {trial}"
        assert (ob_acc % 2 == 1) == bool(obs_direct[0, 0]), f"linearity obs trial {trial}"
    print("multi-error linearity vs direct injection (8 trials)      OK")

    # 3) rest-circuit leak check: with pair noise off, joint parities are
    # identically zero even with q, p_idle on
    rest = build_rest_circuit(distance=d, n_teleport=N, q=0.03, p_idle=0.03)
    m = rest.compile_sampler(seed=5).sample(2000)
    assert not joint_parities(m, prep).any(), "non-pair noise leaked into the visible layer"
    print("rest circuit: visible layer identically zero              OK")

    # 4) accept-all equivalence: two-stage baseline LER == one-pass LER
    p_bell = q = p_idle = 0.02
    shots = 200_000
    full, _ = build_repeated_teleport_z_memory_records(
        distance=d, n_teleport=N, q=q, p_bell=p_bell, p_idle=p_idle
    )
    matcher = pymatching.Matching(full.detector_error_model(decompose_errors=True))
    one = sample_and_decode(full, prep, shots, seed=21)

    rng = np.random.default_rng(42)
    rest = build_rest_circuit(distance=d, n_teleport=N, q=q, p_idle=p_idle)
    dets, obs = rest.compile_detector_sampler(seed=22).sample(
        shots, separate_observables=True
    )
    dets = dets.copy(); obs = obs[:, 0].copy()
    pats_per_round = []
    for r in range(1, N + 1):
        pats = sample_patterns(
            shots, n_data=resp.n_data, n_checks=resp.n_checks,
            p_bell=p_bell, q_anc=q, rng=rng,
        )
        pd, po = pattern_dets_obs(pats, resp, r)
        dets ^= pd; obs ^= po
        pats_per_round.append(pats)
    pred = matcher.decode_batch(dets)[:, 0].astype(bool)
    err2 = pred != obs
    e1, e2 = one["error"].mean(), err2.mean()
    sig = np.sqrt(e1 * (1 - e1) / shots + e2 * (1 - e2) / shots)
    print(f"accept-all: one-pass LER={e1:.5f}  two-stage LER={e2:.5f}  ({abs(e1-e2)/sig:.1f} sigma)")
    assert abs(e1 - e2) < 5 * sig, "accept-all distributions disagree"

    # 5) postselected equivalence under a HARD cut (count <= 1, no tie-break):
    # one-pass mask vs two-stage generation restricted to accepted patterns
    keep1 = (one["count"] <= 1).all(axis=1)
    k1 = one["error"][keep1]
    dets, obs = rest.compile_detector_sampler(seed=23).sample(
        shots, separate_observables=True
    )
    dets = dets.copy(); obs = obs[:, 0].copy()
    accs = []
    for r in range(1, N + 1):
        got: list[Patterns] = []
        n_have = 0
        while n_have < shots:
            pats = sample_patterns(
                2 * shots, n_data=resp.n_data, n_checks=resp.n_checks,
                p_bell=p_bell, q_anc=q, rng=rng,
            )
            counts = pattern_parities(pats, resp).sum(axis=1)
            ok = select(pats, counts <= 1)
            got.append(ok)
            n_have += ok.has_x.shape[0]
            accs.append(ok.has_x.shape[0] / (2 * shots))
        acc_pats = select(concat(got), np.arange(n_have) < shots)
        pd, po = pattern_dets_obs(acc_pats, resp, r)
        dets ^= pd; obs ^= po
    pred = matcher.decode_batch(dets)[:, 0].astype(bool)
    k2 = pred != obs
    e1, e2 = k1.mean(), k2.mean()
    sig = np.sqrt(e1 * (1 - e1) / max(len(k1), 1) + e2 * (1 - e2) / len(k2))
    print(
        f"count<=1 cut: one-pass kept LER={e1:.5f} (n={len(k1)}, accept={keep1.mean():.3f})  "
        f"two-stage kept LER={e2:.5f} (n={len(k2)}, stage-1 accept={np.mean(accs):.3f})  "
        f"({abs(e1-e2)/sig:.1f} sigma)"
    )
    assert abs(e1 - e2) < 5 * sig, "postselected distributions disagree"

    print("=" * 72)
    print("all checks passed")


if __name__ == "__main__":
    _verify()
