"""d-vs-error at fixed acceptance for the 20260718 bell3d 3D-gate postsel.

Mirrors 20260709/analysis/plot_d_vs_error.py, reading the
results_bell3d_postsel/d{d}_bell3d_postsel.npz tallies written by
20260718/postselect_bell3d.py. The "logical error" is MWPM's error on the
Bell-prep joint Z_L (target = mwpm_agree) and the postselection cut is on the
3D gate's log-odds confidence over the measured syndrome volume:

    baseline          = MWPM error, no postselection (= 1 - agree_rate)
    postsel @ accept a = MWPM error among the fraction a of shots the 3D gate
                         is most confident about.

d = 5, 7, 9 only (the d11 gate is still mid-training). NOTE the d9 gate is the
epoch-4/10 best checkpoint (training stalled Jul 23) — its curve is a lower
bound on the converged gate's gain.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/scratch/gpfs/SARANGG/hc3285/logical_bell_stim/20260718/results_bell3d_postsel"
OUT = "/home/hc3285/EA_partial_gap_estimation/20260718/analysis"
dists = [5, 7, 9]
targets = [0.99, 0.95, 0.90, 0.80, 0.50]


def load(d):
    z = np.load(f"{BASE}/d{d}_bell3d_postsel.npz", allow_pickle=True)
    nwrong = z["n_kept"].astype(float) - z["n_kept_correct"].astype(float)
    return (z["acceptance_rate"].astype(float),
            z["postselected_error"].astype(float),
            float(z["baseline_error"]),
            int(z["n_total"]),
            nwrong)


def at_acc(acc, err, nwrong, target):
    """Interpolate postselected error at a target acceptance (NaN if unmeasured)."""
    m = np.isfinite(err) & (acc > 0)
    a, e, w = acc[m], err[m], nwrong[m]
    order = np.argsort(a)
    a, e, w = a[order], e[order], w[order]
    if target < a.min() or target > a.max():
        return float("nan")
    j = np.searchsorted(a, target)
    lo, hi = max(j - 1, 0), min(j, len(a) - 1)
    if w[lo] == 0 or w[hi] == 0:
        return float("nan")
    return float(np.interp(target, a, e))


def main():
    rows = {t: [] for t in targets}
    baselines = []
    print("=== bell3d 3D-gate log-odds postselection (p=q=p_data=0.025, held-out val) ===")
    print(f"{'d':>3} {'n_total':>12} {'baseline':>11} "
          + " ".join(f"acc={t:.0%}".rjust(12) for t in targets))
    for d in dists:
        acc, err, base, n, nwrong = load(d)
        baselines.append(base)
        cells = []
        for t in targets:
            e = at_acc(acc, err, nwrong, t)
            rows[t].append(e)
            cells.append("unmeasured" if not np.isfinite(e) else f"{e:.3e}")
        print(f"{d:>3} {n:>12} {base:>11.3e} " + " ".join(c.rjust(12) for c in cells))

    print("\n--- reduction factor (baseline / postsel error) ---")
    print(f"{'d':>3} " + " ".join(f"acc={t:.0%}".rjust(10) for t in targets))
    for i, d in enumerate(dists):
        cells = []
        for t in targets:
            e = rows[t][i]
            cells.append("  --" if not np.isfinite(e) else f"{baselines[i]/e:8.2f}x")
        print(f"{d:>3} " + " ".join(c.rjust(10) for c in cells))

    fig, ax = plt.subplots(figsize=(6.4, 4.7))
    cmap = plt.cm.viridis(np.linspace(0.12, 0.85, len(targets)))
    da = np.array(dists, float)
    for c, t in zip(cmap, targets):
        y = np.array(rows[t], float)
        ax.plot(da, y, "o-", color=c, lw=2, ms=8, label=f"postsel, accept {t:.0%}")
    ax.plot(da, baselines, "s--", color="0.4", lw=1.8, ms=8,
            label="no postsel (baseline)")

    ax.set_yscale("log")
    ax.set_xticks(dists)
    ax.set_xlabel("code distance $d$")
    ax.set_ylabel("MWPM error (log scale)")
    ax.set_title("3D-gate log-odds postselection, $p=q=p_{data}=0.025$, $R=d$\n"
                 "MWPM error at fixed acceptance vs baseline (d9 gate @ epoch 4/10)",
                 fontsize=11)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = f"{OUT}/d_vs_mwpm_error_bell3d_p025.{ext}"
        fig.savefig(out, dpi=150)
        print("saved", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
