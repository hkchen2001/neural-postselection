"""Postselect bulk blocks, stitch ten into a chain, decode the whole chain.

The MBQC question: if each d-1-layer bulk block is prepared, scored by the
20260828 R=d gate and kept only when it clears a per-block acceptance A, does the
fidelity of the whole 10d-round chain improve -- and how does the per-round error
scale with A?

Blocks are prepared and accepted INDEPENDENTLY and retried, so the cost is 1/A per
block, linear in chain length.  This is not joint acceptance on one long chain,
whose cost would be A^10.

Exactness of the construction (verified by test_stitch_identity.py): block k's
visible layers depend on e_{kR+2..(k+1)R} and m_{kR+1..(k+1)R}, block k+1's on the
next disjoint set, so different blocks' visible volumes are independent in a real
chain and drawing accepted blocks from a pool reproduces the true conditional
distribution.  All cross-block coupling lands in the hidden seam layers, which are
rebuilt from the adjacent blocks' m_seam / m_last rows.

Acceptance sets are NESTED, so one block stream serves every A: a block accepted
at A = 20% is accepted at every larger A.  Chains at different A therefore share
blocks, which makes the A curve a paired comparison rather than five independent
ones -- intended, and the reason the curve is smooth.

Env: DISTANCE, P (=Q=P_READOUT), CKPT, OUT, SEED, N_BLOCKS_TOTAL, BATCH,
     N_CAL, CHAIN_BATCH, TIME_LIMIT_SEC, SAVE_EVERY_SEC, ACCS, TAUS, TIE_BREAK.
"""
from __future__ import annotations

# Handle help before imports or environment-driven simulation setup.
if __name__ == "__main__":
    import sys as _cli_sys
    if any(arg in ("-h", "--help") for arg in _cli_sys.argv[1:]):
        print(__doc__ or "Environment-configured research utility.")
        print("\nConfiguration uses environment variables. See docs/REPRODUCING.md; set input and output paths explicitly.")
        raise SystemExit(0)


import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pymatching
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SCRATCH = "/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation"
for _p in (REPO / "20260824", REPO / "logical_0_preparation", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import chain_stitch as cs                                   # noqa: E402
import chain_windows as cw                                  # noqa: E402
from neural_postselection.data import _materialize_batch, _ShardArrays  # noqa: E402

_sa = importlib.util.spec_from_file_location(
    "arch", REPO / "20260825" / "postselect_logit_sweep_arch.py")
arch = importlib.util.module_from_spec(_sa)
_sa.loader.exec_module(arch)

D = int(os.environ["DISTANCE"])
P = float(os.environ.get("P", "0.01"))
CKPT = Path(os.environ.get("CKPT", f"{SCRATCH}/20260828/models_st_p025/d{D}_st_attn.pt"))
SEED = int(os.environ.get("SEED", "1"))
_slug = f"{P:g}".replace("0.", "")
OUT = Path(os.environ.get(
    "OUT", f"{SCRATCH}/20260831/MBQC/eval/d{D}_chain_p{_slug}_s{SEED}.npz"))
N_TOTAL = int(float(os.environ.get("N_BLOCKS_TOTAL", "1e7")))
BATCH = int(os.environ.get("BATCH", "16384"))
N_CAL = int(float(os.environ.get("N_CAL", "2e5")))
CHAIN_BATCH = int(os.environ.get("CHAIN_BATCH", "8192"))
# Decoding, not block scoring, is the bottleneck, and a shallow A yields 5x more
# chains than a deep one while needing fewer.  Cap the chains DECODED per A so the
# budget goes where the precision is missing.  The cap is a fixed count, not a
# target on n_wrong -- stopping on the outcome would bias the LER.
MAX_CHAINS = int(float(os.environ.get("MAX_CHAINS", "5e5")))
TIME_LIMIT_SEC = float(os.environ.get("TIME_LIMIT_SEC", "82800"))
SAVE_EVERY_SEC = float(os.environ.get("SAVE_EVERY_SEC", "300"))

# Acceptance labels.  In TAUS mode these are only LABELS -- the thresholds come
# from the isolated-block sweep, and the acceptance a chain cell actually
# delivers is measured (n_accepted / n_blocks_seen) as always.
ACCS = [float(x) for x in os.environ.get("ACCS", "1.0,0.8,0.6,0.4,0.2").split(",")]
# TAUS: explicit logit thresholds, one per entry of ACCS, comma separated.  Set
# this to the thresholds the isolated-block sweep used and every chain point is
# a measurement at the SAME decision rule as ler_per_round_vs_d, rather than a
# quantile calibrated to a target acceptance and then interpolated.  A label of
# 1.0 always means no cut (tau = -inf) whatever is passed for it.
TAUS_ENV = os.environ.get("TAUS", "").strip()
# TIE_BREAK=1 (added 2026-09-10, default OFF = behaviour bitwise unchanged): land
# on the requested acceptance EXACTLY.  tau_A is the k-th largest calibration
# logit with k = ceil(A * N_CAL), blocks strictly above tau are kept, and blocks
# AT tau are kept with the probability that makes the total acceptance A.  One
# uniform per block is shared by every A, so the acceptance sets stay nested.
# Needed because the logit is quantised (bf16 under autocast, and an intrinsic
# saturation at the top level for d = 5 at low p), so a plain quantile cut lands
# on a level and overshoots the request.  Ignored in TAUS mode.
TIE_BREAK = os.environ.get("TIE_BREAK", "0") == "1" and not TAUS_ENV
# SCORER (added 2026-09-15, default "nn" = behaviour bitwise unchanged).
#   nn     the checkpoint's confidence logit, as always.
#   count  ORACLE sanity rule, no model: z = -(number of visible detector events
#          in the block).  With TAUS=0 the cut keeps exactly the blocks whose
#          visible bulk is EMPTY; with TIE_BREAK at an A below the empty fraction
#          it keeps a random subsample of them.  Used by 20260915 to measure the
#          hidden-round floor of the chain against the 2D code-capacity LER.
#   pg     (added 2026-09-28) the collaborators' PARTIAL GAP (postselectedqec-main
#          PGEstimator, double-graph method) built from this block's own DEM at
#          p = q = p_readout = P with layers 0 and R hidden: z = -partial_gap of
#          the visible volume, no model.  See 20260928/MBQC/pg_scorer.py.
SCORER = os.environ.get("SCORER", "nn")
assert SCORER in ("nn", "count", "pg"), SCORER
NB = cs.N_BLOCKS


def make_scorer(model, targs, device):
    dfl = bool(targs.get("drop_final_layer", False))
    dil = bool(targs.get("drop_initial_layer", False))
    pfb = bool(targs.get("pf_bulk", False))
    assert dfl and dil and not pfb, f"unexpected input variant: {targs}"
    R = D

    def score(vis):
        """vis: (n, R-1, d-1, d) -> logits.  Goes through the TRAINING loader's own
        transform, with the block written into a synthetic single-block row whose
        two boundary positions are zero and are then dropped by the ckpt's flags."""
        n = vis.shape[0]
        rows = np.zeros((n, R + 1, D - 1, D), dtype=np.uint8)
        rows[:, 1:R] = vis
        a = _ShardArrays(packed=None, unpacked=rows, sample_shape=rows.shape[1:],
                         bits_per_shot=int(np.prod(rows.shape[1:])),
                         y_correct=np.zeros(n, np.uint8), y_real_correct=None,
                         ea_gap=None)
        b = _materialize_batch(a, np.arange(n), Path("<chain>"),
                               drop_final_layer=dfl, pf_bulk=pfb,
                               drop_initial_layer=dil)
        x = b["syndromes"].to(device)
        with torch.no_grad():
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(x)
            else:
                out = model(x)
        return out["confidence_logit"].reshape(-1).float().cpu().numpy()

    return score, dict(drop_final_layer=dfl, drop_initial_layer=dil, pf_bulk=pfb)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if SCORER == "count":
        def score(vis):
            """-(visible detector events); the top level (z = 0) is the empty bulk."""
            return -vis.reshape(vis.shape[0], -1).sum(axis=1).astype(np.float64)
        variant = {"scorer": "count", "drop_final_layer": True, "drop_initial_layer": True,
                   "pf_bulk": False}
        print(f"  d={D} p={P} scorer=COUNT (no model; z = -n_visible_events) {variant}",
              flush=True)
    elif SCORER == "pg":
        sys.path.insert(0, str(REPO / "20260928" / "MBQC"))
        import pg_scorer                                         # noqa: E402
        score, variant = pg_scorer.make_scorer(D, P)
        print(f"  d={D} p={P} scorer=PG (no model; z = -partial_gap, {variant['method']}) {variant}",
              flush=True)
    else:
        model, targs = arch.load_checkpoint_arch(CKPT, device)
        model.eval()
        score, variant = make_scorer(model, targs, device)
        print(f"  d={D} p={P} ckpt={CKPT.name} device={device} {variant}", flush=True)

    sampler = cs.Sampler(D, p=P, q=P, p_readout=P, seed=SEED * 1_000_003 + D)
    chain = cw.build_chain(D, p=P, q=P, p_readout=P)
    matcher = pymatching.Matching.from_detector_error_model(chain.detector_error_model())
    nl = cw.chain_rounds(D) + 1
    print(f"  chain: {cw.chain_rounds(D)} rounds, {chain.num_detectors} detectors, "
          f"{nl} layers", flush=True)

    # ---- calibration: the A-quantiles of the block logit distribution --------
    cal = []
    got = 0
    while got < N_CAL:
        n = min(BATCH, N_CAL - got)
        cal.append(score(sampler.blocks(n)["vis"]))
        got += n
    cal = np.concatenate(cal)
    if TAUS_ENV:
        _tl = [float(x) for x in TAUS_ENV.split(",")]
        assert len(_tl) == len(ACCS), f"TAUS has {len(_tl)} entries, ACCS {len(ACCS)}"
        taus = {a: (-np.inf if a >= 1.0 else t) for a, t in zip(ACCS, _tl)}
        print("  thresholds taken from the isolated-block sweep, NOT calibrated here",
              flush=True)
    elif TIE_BREAK:
        zs = np.sort(cal)[::-1]
        taus, fracs = {}, {}
        for a in ACCS:
            if a >= 1.0:
                taus[a], fracs[a] = -np.inf, 1.0
                continue
            k = int(np.ceil(a * len(zs)))
            t = float(zs[k - 1])
            above = float(np.mean(cal > t))
            at = float(np.mean(cal == t))
            taus[a] = t
            fracs[a] = float(np.clip((a - above) / at, 0.0, 1.0))
        rng_tie = np.random.default_rng(SEED * 7919 + D)
        print("  exact acceptance: randomized tie-break at tau", flush=True)
    else:
        taus = {a: (-np.inf if a >= 1.0 else float(np.quantile(cal, 1.0 - a)))
                for a in ACCS}
    if not TIE_BREAK:
        fracs = {a: 1.0 for a in ACCS}
    print(f"  calibration on {len(cal):,} blocks: logit mean {cal.mean():+.4f} "
          f"sd {cal.std():.4f}", flush=True)
    for a in ACCS:
        print(f"    A={a:.0%}  tau={taus[a]:+.4f}"
              + (f"  keep-at-tau={fracs[a]:.4f}" if TIE_BREAK else ""), flush=True)

    # ---- main loop -----------------------------------------------------------
    buf = {a: [] for a in ACCS}          # accepted blocks not yet spent on a chain
    n_chain = {a: 0 for a in ACCS}
    n_wrong = {a: 0 for a in ACCS}
    n_blocks_seen = 0
    n_accepted = {a: 0 for a in ACCS}
    pend = {a: [] for a in ACCS}         # assembled chains awaiting a decode batch

    dec_shots, dec_time = 0, 0.0

    def flush_chains(a, force=False):
        """Turn buffered accepted blocks into chains, decode, tally."""
        nonlocal dec_shots, dec_time
        if n_chain[a] >= MAX_CHAINS:
            buf[a].clear()
            return
        take = (len(buf[a]) // NB) * NB
        if take:
            sel = buf[a][:take]
            del buf[a][:take]
            m = take // NB
            blocks = {k: np.stack([s[k] for s in sel], axis=0).reshape(
                          (m, NB) + sel[0][k].shape) for k in sel[0]}
            sm = [sampler.seams(m) for _ in range(NB)]
            seams = {k: np.stack([x[k] for x in sm], axis=1) for k in sm[0]}
            vol, obs = cs.assemble(D, blocks, seams, sampler.readout(m))
            pend[a].append((vol.reshape(m, -1), obs))
        tot = sum(v.shape[0] for v, _ in pend[a])
        if pend[a] and (tot >= CHAIN_BATCH or force):
            V = np.concatenate([v for v, _ in pend[a]])
            O = np.concatenate([o for _, o in pend[a]])
            pend[a] = []
            td = time.time()
            pred = matcher.decode_batch(V)[:, 0].astype(np.uint8)
            dec_time += time.time() - td
            dec_shots += len(O)
            n_chain[a] += len(O)
            n_wrong[a] += int((pred != O).sum())

    def save():
        d = {
            "acceptance_grid": np.array(ACCS, float),
            "tau": np.array([taus[a] for a in ACCS], float),
            "tie_frac": np.array([fracs[a] for a in ACCS], float),
            "n_blocks_seen": np.array(n_blocks_seen),
            "n_accepted": np.array([n_accepted[a] for a in ACCS], np.int64),
            "n_chains": np.array([n_chain[a] for a in ACCS], np.int64),
            "n_wrong": np.array([n_wrong[a] for a in ACCS], np.int64),
            "cal_logits_hist": np.histogram(cal, bins=401, range=(-10, 10))[0],
            "cal_count_hist": (np.bincount((-cal).astype(np.int64), minlength=64)
                               if SCORER == "count" else np.zeros(0, np.int64)),
            "metadata_json": json.dumps({
                "distance": D, "p": P, "q": P, "p_readout": P,
                "rounds": cw.chain_rounds(D), "n_blocks_per_chain": NB,
                "block_visible_layers": D - 1,
                "checkpoint": str(CKPT) if SCORER == "nn" else f"none (SCORER={SCORER})",
                "scorer": SCORER,
                "ckpt_input_variant": variant, "seed": SEED,
                "decoder": f"pymatching {pymatching.__version__} from chain DEM",
                "construction": "independent block prep + retry; blocks stitched "
                                "with fresh seam data errors; see chain_stitch.py",
                "note": "acceptance sets are nested; chains at different A share "
                        "blocks (paired comparison)",
                "tau_source": ("isolated-block sweep (matched decision rule)"
                               if TAUS_ENV else
                               ("k-th largest calibration logit + randomized "
                                "tie-break at tau (exact acceptance)" if TIE_BREAK
                                else "quantile calibration on this cell")),
                "acceptance_labels_are_nominal": bool(TAUS_ENV),
                "tie_break": bool(TIE_BREAK),
            }),
        }
        np.savez_compressed(OUT, **d)

    last_save = time.time()
    while n_blocks_seen < N_TOTAL and time.time() - t0 < TIME_LIMIT_SEC:
        n = min(BATCH, N_TOTAL - n_blocks_seen)
        b = sampler.blocks(n)
        z = score(b["vis"])
        n_blocks_seen += n
        if TIE_BREAK:
            u = rng_tie.random(n)
        for a in ACCS:
            if TIE_BREAK:
                keep = np.flatnonzero((z > taus[a]) | ((z == taus[a]) & (u < fracs[a])))
            else:
                keep = np.flatnonzero(z >= taus[a])
            n_accepted[a] += len(keep)
            for i in keep:
                buf[a].append({k: b[k][i] for k in b})
            flush_chains(a)
        if time.time() - last_save > SAVE_EVERY_SEC:
            save()
            last_save = time.time()
            el = time.time() - t0
            print(f"  blocks={n_blocks_seen:,} ({n_blocks_seen/el:,.0f}/s)  "
                  f"decode {dec_shots/max(dec_time,1e-9):,.0f} chains/s "
                  f"({100*dec_time/el:.0f}% of wall)  "
                  + "  ".join(f"A{a:.0%}:{n_chain[a]:,}ch/{n_wrong[a]:,}w"
                              for a in ACCS), flush=True)

    for a in ACCS:
        flush_chains(a, force=True)
    save()

    el = time.time() - t0
    print(f"\n=== d={D} p={P}: {n_blocks_seen:,} blocks in {el:.0f}s "
          f"({n_blocks_seen/el:,.0f} blocks/s; decode "
          f"{dec_shots/max(dec_time,1e-9):,.0f} chains/s, "
          f"{100*dec_time/el:.0f}% of wall) ===", flush=True)
    print("    A    tau      acc.meas   chains     wrong    chain LER      "
          "per-round eps      ratio")
    base = None
    for a in ACCS:
        if n_chain[a] == 0:
            print(f"  {a:4.0%}   -- no chains built --", flush=True)
            continue
        ler = n_wrong[a] / n_chain[a]
        eps = 1 - (1 - ler) ** (1 / cw.chain_rounds(D))
        if base is None and eps > 0:
            base = eps
        if n_wrong[a] == 0:
            # A cell can exhaust its wrong shots at a deep cut.  Report the
            # 95% upper bound (3/n by the rule of three), never a ratio built
            # on a zero -- an infinite gain is an unmeasured one.
            ub = 1 - (1 - 3.0 / n_chain[a]) ** (1 / cw.chain_rounds(D))
            print(f"  {a:4.0%}  {taus[a]:+7.3f}  {n_accepted[a]/n_blocks_seen:7.4f}  "
                  f"{n_chain[a]:9,}  {0:8,}  {0.0:.5e}  <{ub:.2e}     "
                  f">{base/ub if base else float('nan'):5.1f}x  (95% UB)", flush=True)
            continue
        rel = 1 / np.sqrt(n_wrong[a])
        ratio = f"{base / eps:6.2f}x" if base else "    --"
        print(f"  {a:4.0%}  {taus[a]:+7.3f}  {n_accepted[a]/n_blocks_seen:7.4f}  "
              f"{n_chain[a]:9,}  {n_wrong[a]:8,}  {ler:.5e}  {eps:.5e}  "
              f"{ratio}  (+-{rel*100:.1f}%)", flush=True)
    print(f"  output: {OUT}", flush=True)


if __name__ == "__main__":
    main()
