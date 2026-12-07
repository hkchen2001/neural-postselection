"""Read the chain tallies, tabulate per-round eps vs acceptance, and compare a
block-in-a-chain against the same gate on an isolated block.

Two figures:

  chain_eps_vs_acceptance   per-round eps against MEASURED acceptance, one panel
                            per rate, one curve per d.  The A=100% point is the
                            unpostselected chain.
  chain_vs_isolated         the reduction factor of the chain (solid) against the
                            reduction factor the same gate gets sweeping a single
                            R=d block to the same acceptance (dashed).

Why the two reduction factors are comparable even though the chain is 10d rounds
and the block is d.  Within each setup the ratio is taken against that setup's own
A=100% point, and the round count enters eps identically in numerator and
denominator, so it cancels exactly.

What does NOT cancel is the invisible layers, and the accounting there is NOT in
the chain's disfavour: a standalone block hides 2 of its d+1 layers (its own
fresh-|0> and readout), while the chain hides 11 of 10d+1 -- index 0, the nine
internal seams, and the final readout -- i.e. 1.1 per block against 2.  So neither
direction of this ratio is a bounded quantity; it is a straight comparison of two
different invisible neighbourhoods.

Acceptance is read from n_accepted / n_blocks_seen, never from the grid label: at
low p the gate's logit saturates into ties and a quantile threshold cannot land on
the requested A (d5/p=0.005 delivers 0.4725 for both A=40% and A=20%, i.e. one cut
printed twice).  Duplicate measured acceptances are collapsed.

Error bars are 1/sqrt(kept wrong) on the postselected point.  The acceptance sets
are nested, so a deep cut keeps a subset of a light cut's chains and the points are
strongly correlated; these bars are the right size for one point but must not be
differenced across acceptances.  See ../bootstrap_acc_monotonicity.py for the
paired treatment on the isolated-block side.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

S = Path("/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation")
CE = S / "20260831/MBQC/eval"
SE = S / "20260831/eval"
OUT = Path("/home/hc3285/EA_partial_gap_estimation/20260831/MBQC")

DS = (5, 7, 9)
RATES = [("0.025", "p = 0.025  (in-distribution)"),
         ("02", "p = 0.02"), ("01", "p = 0.01"), ("005", "p = 0.005")]
SLUG = {"0.025": "025", "02": "02", "01": "01", "005": "005"}
PVAL = {"0.025": 0.025, "02": 0.02, "01": 0.01, "005": 0.005}
MIN_WRONG = 5.0
COL = {5: "#D55E00", 7: "#0072B2", 9: "#009E73"}

# Cells read off a CHECKPOINTED tally of a job that has not finished.  The tally
# is complete for the shots streamed so far, so the numbers are unbiased -- they
# will only tighten.  Marked "*" in the tables and hollow in the figures.
# All twelve chain cells and all fifteen isolated-block cells are COMPLETED
# as of 2026-09-02 (d9 arm 13285038-41, d7/p=0.005 13261509), so nothing is
# read off a checkpointed tally any more.
PARTIAL_CHAIN = set()
PARTIAL_ISO = set()


# ---------------------------------------------------------------- chain side
def chain(d, slug):
    """-> (acc, eps, wrong, eps_base) or None.  Duplicate acceptances collapsed."""
    f = CE / f"d{d}_chain_p{SLUG[slug]}_s1.npz"
    if not f.exists():
        return None
    with np.load(f, allow_pickle=True) as z:
        seen = float(z["n_blocks_seen"])
        acc = z["n_accepted"].astype(float) / seen
        nch = z["n_chains"].astype(float)
        nw = z["n_wrong"].astype(float)
        rounds = 10 * d
    ler = np.divide(nw, nch, out=np.full_like(nw, np.nan), where=nch > 0)
    eps = 1.0 - (1.0 - ler) ** (1.0 / rounds)
    keep = np.isfinite(eps) & (nw >= MIN_WRONG)
    acc, eps, nw = acc[keep], eps[keep], nw[keep]
    _, first = np.unique(np.round(acc, 6), return_index=True)
    o = np.sort(first)
    acc, eps, nw = acc[o], eps[o], nw[o]
    base = eps[np.argmax(acc)]
    return acc, eps, nw, base


# ------------------------------------------------------------- isolated side
def isolated(d, slug):
    """The stream sweep of one R=d block -> (acc, LER, wrong, baseline LER)."""
    if slug == "005" and d == 9:
        fs = [SE / f"d9_st025_p005_s{s}_logit_tally.npz" for s in (1001, 1002, 1003, 1004)]
    else:
        fs = [SE / f"d{d}_st025_p{SLUG[slug]}_s1001_logit_tally.npz"]
    fs = [f for f in fs if f.exists()]
    if not fs:
        return None
    n = nc = 0.0
    kept = keptc = None
    for f in fs:
        with np.load(f, allow_pickle=True) as z:
            n += float(z["n_total"])
            nc += float(z["n_correct"])
            k, kc = z["n_kept"].astype(float), z["n_kept_correct"].astype(float)
            kept = k if kept is None else kept + k
            keptc = kc if keptc is None else keptc + kc
    a = kept / n
    w = kept - keptc
    e = np.divide(w, kept, out=np.zeros_like(w), where=kept > 0)
    o = np.argsort(a)
    return a[o], e[o], w[o], 1.0 - nc / n


def iso_at(cur, a):
    """Reduction factor of the isolated block at acceptance a, or None."""
    if cur is None:
        return None
    e = float(np.interp(a, cur[0], cur[1]))
    w = float(np.interp(a, cur[0], cur[2]))
    return None if (w < MIN_WRONG or e <= 0) else (cur[3] / e, cur[3] / e / np.sqrt(w))


# ------------------------------------------------------------------- tables
print("=" * 78)
print("CHAIN: per-round eps vs MEASURED acceptance (10d rounds, 10 blocks)")
print("=" * 78)
rows = {}
for slug, title in RATES:
    print(f"\n--- {title}")
    for d in DS:
        c = chain(d, slug)
        if c is None:
            print(f"  d={d}   (no tally)")
            continue
        acc, eps, nw, base = c
        rows[(slug, d)] = c
        star = " *partial" if (slug, d) in PARTIAL_CHAIN else ""
        print(f"  d={d}  baseline eps = {base:.4e}{star}")
        for a, e, w in zip(acc, eps, nw):
            if a > 0.999:
                continue
            print(f"       acc={a:6.4f}   eps={e:.4e}   {base/e:6.2f}x"
                  f"   (+-{100/np.sqrt(w):.1f}%, {int(w):,} wrong)")

print()
print("=" * 78)
print("CHAIN vs ISOLATED BLOCK, same gate, matched MEASURED acceptance")
print("reduction factor, each against its own unpostselected point")
print("=" * 78)
print(f"{'rate':>8} {'d':>3} {'acc':>7} {'chain':>9} {'isolated':>11} {'ratio':>8}")
for slug, title in RATES:
    for d in DS:
        c = rows.get((slug, d))
        if c is None:
            continue
        iso = isolated(d, slug)
        acc, eps, nw, base = c
        for a, e, w in zip(acc, eps, nw):
            if a > 0.999:
                continue
            i = iso_at(iso, a)
            if i is None:
                continue
            ch = base / e
            star = "  *" if ((slug, d) in PARTIAL_CHAIN
                             or (slug, d) in PARTIAL_ISO) else ""
            print(f"{PVAL[slug]:>8} {d:>3} {a:>7.4f} {ch:>7.2f}x"
                  f"  {i[0]:>9.2f}x  {ch/i[0]:>7.2f}{star}")

# ------------------------------------------- figure 1: eps vs acceptance
fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.6), sharey=False)
for ax, (slug, title) in zip(axes, RATES):
    for d in DS:
        c = rows.get((slug, d))
        if c is None:
            continue
        acc, eps, nw, base = c
        part = (slug, d) in PARTIAL_CHAIN
        ax.errorbar(acc, eps, yerr=eps / np.sqrt(nw),
                    fmt="o:" if part else "o-", color=COL[d],
                    mfc="none" if part else COL[d],
                    lw=1.8, ms=5, capsize=2.5,
                    label=f"d = {d}" + (" (partial)" if part else ""))
        ax.plot([1.0], [base], "o", mfc="none", color=COL[d], ms=8)
    ax.set_yscale("log")
    ax.set_xlabel("measured acceptance per block")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=9, loc="upper left")
axes[0].set_ylabel(r"per-round $\varepsilon$  (chain of $10d$ rounds)")
fig.suptitle("Per-block postselection on a 10-block chain: open marker = no postselection",
             fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"chain_eps_vs_acceptance.{ext}", dpi=150, bbox_inches="tight")

# ------------------------------------ figure 2: chain vs isolated block
fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.6), sharey=True)
for ax, (slug, title) in zip(axes, RATES):
    for d in DS:
        c = rows.get((slug, d))
        if c is None:
            continue
        acc, eps, nw, base = c
        m = acc < 0.999
        part = (slug, d) in PARTIAL_CHAIN or (slug, d) in PARTIAL_ISO
        ax.errorbar(acc[m], base / eps[m], yerr=(base / eps[m]) / np.sqrt(nw[m]),
                    fmt="o:" if part else "o-", color=COL[d],
                    mfc="none" if part else COL[d],
                    lw=1.8, ms=5, capsize=2.5,
                    label=f"d = {d}  chain" + (" (partial)" if part else ""))
        iso = isolated(d, slug)
        pts = [(a, iso_at(iso, a)) for a in acc[m]]
        pts = [(a, r) for a, r in pts if r]
        if pts:
            ax.plot([a for a, _ in pts], [r[0] for _, r in pts], "s--",
                    color=COL[d], lw=1.4, ms=4.5, mfc="none",
                    label=f"d = {d}  isolated")
    ax.axhline(1.0, color="k", lw=0.8, alpha=0.5)
    ax.set_xlabel("measured acceptance")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
axes[0].set_ylabel("error reduction vs. its own no-postselection point")
fig.suptitle("A block inside a chain vs. the same gate on an isolated block, "
             "matched acceptance", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"chain_vs_isolated.{ext}", dpi=150, bbox_inches="tight")

print("\n* = read off a checkpointed tally of a running job; unbiased, will tighten.")
print(f"wrote {OUT}/chain_eps_vs_acceptance.{{png,pdf}}")
print(f"wrote {OUT}/chain_vs_isolated.{{png,pdf}}")
