"""Combined signed-|logit| PDFs of the d=5,7,9 online gates (APS-style curves).

One curve per distance: the full PDF of s = +|logit| (offline decoder correct)
/ -|logit| (incorrect), class-prior-weighted so each curve integrates to 1.
Inputs: analysis/d{5,7,9}_logits.npz (first val-split file; best checkpoint at
extraction time: d5 ep10, d7 ep9, d9 ep5).
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRATCH = "/scratch/gpfs/SARANGG/hc3285/logical_bell_stim/20260715/analysis"
OUT = "/home/hc3285/EA_partial_gap_estimation/20260715/signed_logit_pdf_all"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.major.size": 3.5,
    "xtick.major.size": 3.5,
    "ytick.minor.size": 2.0,
    "xtick.minor.size": 2.0,
    "legend.frameon": False,
})

COLORS = {5: "#2a78d6", 7: "#008300", 9: "#e34948"}  # categorical slots 1, 2, 8

bins = np.arange(-9.2, 10.61, 0.2)
centers = 0.5 * (bins[:-1] + bins[1:])

fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=300)
def smooth_side(p: np.ndarray) -> np.ndarray:
    """3-bin binomial smoothing of the nonzero support (renormalizing edges)."""
    k = np.array([0.25, 0.5, 0.25])
    w = (p > 0).astype(float)
    num = np.convolve(p, k, mode="same")
    den = np.convolve(w, k, mode="same")
    out = np.zeros_like(p)
    nz = (w > 0) & (den > 0)
    out[nz] = num[nz] / den[nz]
    return out


for d in (5, 7, 9):
    dat = np.load(f"{SCRATCH}/d{d}_logits.npz")
    lg, y = dat["logits"], dat["y"]
    s = np.where(y == 1, np.abs(lg), -np.abs(lg))
    pdf, _ = np.histogram(s, bins=bins, density=True)
    # isolated bins (empty on both sides) -> markers, not line segments
    nz = pdf > 0
    iso = nz & ~np.roll(nz, 1) & ~np.roll(nz, -1)
    line = pdf.copy()
    line[iso] = 0.0
    # smooth each sign separately: the s=0 notch is a real class boundary
    neg, pos = centers < 0, centers >= 0
    line[neg] = smooth_side(line[neg])
    line[pos] = smooth_side(line[pos])
    line = np.ma.masked_where(line == 0, line)  # break the line where support ends
    ax.plot(centers, line, lw=1.1, color=COLORS[d], label=rf"$d = {d}$")

ax.axvline(0, color="0.45", lw=0.7, zorder=0)
ax.set_yscale("log")
ax.set_xlim(-9.2, 10.6)
ax.set_ylim(1e-6, 1.2)
ax.set_xlabel(r"signed logit $s$   ($s = +|\lambda|$: decoder correct;"
              r" $s = -|\lambda|$: decoder wrong)")
ax.set_ylabel(r"probability density $P(s)$")

ax.text(-4.8, 0.35, "decoder wrong", ha="center", fontsize=9, color="0.25")
ax.text(3.6, 0.35, "decoder correct", ha="center", fontsize=9, color="0.25")
ax.set_title(r"$p_{\mathrm{bell}} = 0.1,\ q = 0.01$", fontsize=10)
ax.legend(loc="lower right", handlelength=1.6,
          frameon=True, edgecolor="0.3", fancybox=False, framealpha=1.0)

fig.tight_layout(pad=0.3)
fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png")
print("wrote", OUT + ".pdf")
