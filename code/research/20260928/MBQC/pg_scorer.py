"""Partial-gap block scorer: the collaborators' PGEstimator (postselectedqec-main,
double-graph method) bound to OUR chain block and OUR phenomenological noise.

The block is 20260824/build_circuit.py at p = q = p_readout = P (the 20260922 chain
rate): R = d rounds, detector layers 0..R of d(d-1) Z-checks, layer 0 = the hidden
noisy initial layer, layer R = the hidden noisy readout layer, layers 1..R-1 = the
visible volume the gates see.  PGEstimator needs the logical observable as one
extra DETECTOR (the last column), so the block's OBSERVABLE_INCLUDE is rewritten as
a DETECTOR on the same records (deterministic in the |0> memory).  The estimator is
built from that circuit's own DEM, hidden_layers = [0, R] (their "symmetric hiding"),
so the marginalisation over the hidden layers uses exactly this noise model, noisy
readout included -- no label, no training.

score(vis) = -partial_gaps of double_graph_pg: their partial gap is
log P(error | visible) - log P(all | visible) <= 0, so the NEGATIVE is the keep
score (higher = more confident the block decodes correctly); the empty visible bulk
is its top level.  Their `estimate_partial_gap` (three hypotheses) does not run on
this graph (boundary width mismatch) and `recursive_shadow_estimation` is a per-shot
Python loop; only the double-graph method is used.

PG_METHOD (added 2026-09-28, default double_graph_pg = behaviour bitwise unchanged):
  double_graph_pg               the method above.
  recursive_shadow_estimation   their critical-string search ("string splitting"; the
      method their own repeated-postselection drivers call): per block, decode under
      each logical assumption, find the critical string where the two matchings of
      the implied full syndrome disagree, flip the hidden-layer sites under it and
      recurse (max_depth = 3, their default).  score = +inferred_gaps (theirs is
      log P(all | visible) - log P(error | visible) >= 0, higher = keep).  Their
      function is called unmodified, one block at a time; the adapter only evaluates
      each DISTINCT visible syndrome once (the score is a deterministic function of
      it), which matters at d = 5 / low p where syndromes repeat.

    python 20260928/MBQC/pg_scorer.py --selftest      # geometry, d=3 exact check, ordering
    python 20260928/MBQC/pg_scorer.py --rate 9 0.005  # blocks/s on this core
"""
from __future__ import annotations

# Handle help before imports or environment-driven simulation setup.
if __name__ == "__main__":
    import sys as _cli_sys
    if any(arg in ("-h", "--help") for arg in _cli_sys.argv[1:]):
        print(__doc__ or "Environment-configured research utility.")
        print("\nConfiguration uses environment variables. See docs/REPRODUCING.md; set input and output paths explicitly.")
        raise SystemExit(0)

from pathlib import Path

import os
import sys
import time
import types

import numpy as np
import pymatching
import stim

REPO = str(Path(__file__).resolve().parents[2])
for _p in (f"{REPO}/20260824", f"{REPO}/logical_0_preparation", f"{REPO}/postselectedqec-main/src"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.modules.setdefault("tqdm", types.SimpleNamespace(tqdm=lambda it, **k: it))   # not in neural_qec

from build_circuit import build_circuit          # noqa: E402
from gap_estimation import PGEstimator           # noqa: E402

METHOD = os.environ.get("PG_METHOD", "double_graph_pg")
assert METHOD in ("double_graph_pg", "recursive_shadow_estimation"), METHOD
MAX_DEPTH = int(os.environ.get("PG_MAX_DEPTH", "3"))          # their default
CACHE_MAX = int(float(os.environ.get("PG_CACHE_MAX", "3e6")))  # distinct syndromes remembered


def logical_det_circuit(d: int, p: float) -> stim.Circuit:
    """The 20260824 block at p = q = p_readout = p with Z_L as the last DETECTOR."""
    c = build_circuit(d, rounds=d, p=p, q=p, p_readout=p)
    out = stim.Circuit()
    n_obs = 0
    for inst in c:
        if inst.name == "OBSERVABLE_INCLUDE":
            out.append("DETECTOR", inst.targets_copy())
            n_obs += 1
        else:
            out.append(inst)
    assert n_obs == 1, n_obs
    return out


def make_estimator(d: int, p: float):
    """(circuit, full_matcher, PGEstimator) for the block; asserts the layer geometry."""
    c = logical_det_circuit(d, p)
    m = pymatching.Matching(c.detector_error_model())
    nhd, R = d * (d - 1), d
    assert c.num_observables == 0
    assert m.num_detectors == (R + 1) * nhd + 1, (m.num_detectors, (R + 1) * nhd + 1)
    assert not m.has_boundary_edge(m.num_detectors - 1), "logical detector has a boundary edge"
    pge = PGEstimator(m, nhd, hidden_layers=[0, R])
    assert pge.num_layers == R + 1 and pge.visible_layers == list(range(1, R)), pge.visible_layers
    assert pge.partial_num_detectors == (R - 1) * nhd + 1
    assert pge.double_matcher is not None
    return c, m, pge


def make_scorer(d: int, p: float):
    """score(vis): (n, R-1, d-1, d) uint8 -> keep score (n,) float64, and a description."""
    c, m, pge = make_estimator(d, p)
    width = pge.partial_num_detectors

    def score_double(vis: np.ndarray) -> np.ndarray:
        n = vis.shape[0]
        part = np.zeros((n, width), dtype=np.uint8)
        part[:, :-1] = vis.reshape(n, -1)          # layers 1..R-1, check order = detector order
        return -pge.double_graph_pg(part)["partial_gaps"]

    cache: dict = {}

    def score_shadow(vis: np.ndarray) -> np.ndarray:
        n = vis.shape[0]
        flat = np.ascontiguousarray(vis.reshape(n, -1).astype(np.uint8))
        keys = np.packbits(flat, axis=1)
        uk, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        zu = np.empty(len(uk), dtype=np.float64)
        todo = []
        for j in range(len(uk)):
            v = cache.get(uk[j].tobytes())
            if v is None:
                todo.append(j)
            else:
                zu[j] = v
        if todo:
            part = np.zeros((len(todo), width), dtype=np.uint8)
            part[:, :-1] = flat[first[todo]]
            g = pge.recursive_shadow_estimation(part, max_depth=MAX_DEPTH, disable_bar=True)["inferred_gaps"]
            zu[todo] = g
            if len(cache) < CACHE_MAX:
                for j, v in zip(todo, g):
                    cache[uk[j].tobytes()] = float(v)
        return zu[inv]

    shadow = METHOD == "recursive_shadow_estimation"
    score = score_shadow if shadow else score_double
    desc = {"scorer": "pg", "method": METHOD, "hidden_layers": [0, d],
            "estimator": "postselectedqec-main/src/gap_estimation.py PGEstimator",
            "circuit": "20260824/build_circuit.py at p=q=p_readout, OBSERVABLE_INCLUDE -> DETECTOR",
            "full_detectors": int(m.num_detectors), "partial_width": int(width),
            "score": "+inferred_gaps (higher = keep)" if shadow else "-partial_gaps (higher = keep)",
            **({"max_depth": MAX_DEPTH, "distinct_syndrome_cache": CACHE_MAX} if shadow else {}),
            "drop_final_layer": True, "drop_initial_layer": True, "pf_bulk": False}
    return score, desc


def selftest(seed: int = 3, shots: int = 400) -> None:
    import itertools
    import scipy.special as spc
    # 1. geometry at d = 3, 5, 7
    for d in (3, 5, 7):
        make_estimator(d, 0.02)
    print("[selftest] geometry d=3,5,7 OK")
    # 2. d = 3: rank agreement with an EXACT two-layer marginalisation (2^12 configs)
    d, p = 3, 0.03
    c, m, pge = make_estimator(d, p)
    nhd, R = d * (d - 1), d
    full = c.compile_detector_sampler(seed=seed).sample(shots).astype(np.uint8)
    vis = full[:, nhd:R * nhd].reshape(shots, R - 1, d - 1, d)
    score, _ = make_scorer(d, p)
    z = score(vis)
    W = np.zeros((shots, 2 ** (2 * nhd), 2))
    buf = full.copy()
    for i, combo in enumerate(itertools.product([0, 1], repeat=2 * nhd)):
        buf[:, :nhd] = combo[:nhd]; buf[:, R * nhd:(R + 1) * nhd] = combo[nhd:]
        buf[:, -1] = 0; _, w0 = m.decode_batch(buf, return_weights=True)
        buf[:, -1] = 1; _, w1 = m.decode_batch(buf, return_weights=True)
        W[:, i, 0] = w0; W[:, i, 1] = w1
    prob = spc.logsumexp(-W, axis=2); gap = np.abs(W[:, :, 1] - W[:, :, 0])
    exact = np.abs(spc.logsumexp(prob - gap, axis=1) - spc.logsumexp(prob, axis=1))
    rk = lambda a: np.argsort(np.argsort(a))
    rho = np.corrcoef(rk(exact), rk(z))[0, 1]
    print(f"[selftest] d=3 p={p}: Spearman(score, exact two-layer partial gap) = {rho:.3f} over {shots} shots")
    assert rho > 0.9, rho
    # 3. empty visible bulk is the top level; injected events lower the score
    z0 = score(np.zeros((1, R - 1, d - 1, d), np.uint8))[0]
    inj = np.zeros((3, R - 1, d - 1, d), np.uint8)
    inj[0, 0, 0, 0] = 1; inj[1, 0, 0, 0] = 1; inj[1, 0, 0, 1] = 1; inj[2, 1, 1, 2] = 1
    zi = score(inj)
    if METHOD == "double_graph_pg":
        assert z0 >= z.max() - 1e-9, (z0, z.max())
        assert (zi < z0).all(), (z0, zi)
        print(f"[selftest] empty bulk score {z0:.3f} = top level (sampled max {z.max():.3f}); "
              f"injected {np.round(zi, 3).tolist()} all lower")
    else:
        # the critical-string search is a heuristic lower bound on P(error): the empty bulk is
        # NOT its top level (a few % of non-empty blocks outscore it); reported, not asserted
        ne = vis.reshape(shots, -1).any(axis=1)
        print(f"[selftest] empty bulk score {z0:.3f}, sampled max {z.max():.3f}; "
              f"{int((ne & (z > z0 + 1e-9)).sum())} of {int(ne.sum())} non-empty blocks score above the empty "
              f"bulk (property of the estimator); injected {np.round(zi, 3).tolist()}")
    # 4. deterministic and batch-independent
    assert np.array_equal(score(vis[:50]), z[:50])
    if METHOD == "recursive_shadow_estimation":
        # 5. the adapter (distinct syndromes once, remembered) == their function called directly
        for dd, pp, nn in ((3, 0.03, 200), (5, 0.005, 300), (5, 0.025, 100)):
            cc, mm, pg2 = make_estimator(dd, pp)
            nh = dd * (dd - 1)
            f = cc.compile_detector_sampler(seed=seed + dd).sample(nn).astype(np.uint8)
            part = np.zeros((nn, pg2.partial_num_detectors), np.uint8)
            part[:, :-1] = f[:, nh:dd * nh]
            direct = pg2.recursive_shadow_estimation(part.copy(), max_depth=MAX_DEPTH)["inferred_gaps"]
            sc, _ = make_scorer(dd, pp)
            v = f[:, nh:dd * nh].reshape(nn, dd - 1, dd - 1, dd)
            a1 = sc(v); a2 = sc(v[::-1])[::-1]        # second call is served from memory
            assert np.array_equal(a1, direct) and np.array_equal(a2, direct), (dd, pp)
            print(f"[selftest] d={dd} p={pp}: adapter == recursive_shadow_estimation called directly, "
                  f"bitwise, {nn} blocks; gap range [{direct.min():.3f}, {direct.max():.3f}], "
                  f"{int((direct < 0).sum())} negative (their estimate is not bounded below by 0)")
    print(f"[selftest] all passed (method {METHOD})")


def rate(d: int, p: float, n: int = 8192) -> float:
    c, m, pge = make_estimator(d, p)
    score, _ = make_scorer(d, p)
    full = c.compile_detector_sampler(seed=1).sample(n).astype(np.uint8)
    nhd, R = d * (d - 1), d
    vis = full[:, nhd:R * nhd].reshape(n, R - 1, d - 1, d)
    t = time.time(); z = score(vis); dt = time.time() - t
    print(f"[rate] d={d} p={p}: {n / dt:,.0f} blocks/s  (score mean {z.mean():.3f}, top {z.max():.3f}, "
          f"frac at top {np.mean(z == z.max()):.3f})")
    return n / dt


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--rate" in sys.argv:
        i = sys.argv.index("--rate")
        rate(int(sys.argv[i + 1]), float(sys.argv[i + 2]))
    else:
        print(__doc__)
