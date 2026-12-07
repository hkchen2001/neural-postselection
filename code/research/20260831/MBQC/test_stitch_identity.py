"""The stitched chain must be the stim chain, when nothing is postselected.

With A = 100% the block pool is unfiltered, so a stitched chain is just a chain
sampled a different way.  If the numpy error-level sampler or the seam algebra is
wrong, the two disagree -- in the per-layer firing profile, in the decoded LER, or
in both.  Checks:

  1. single data error in round t fires exactly layer t-1  (numpy model)
  2. single measurement error at round t fires layers t-1 and t (the vertical edge)
  3. per-layer firing profile matches stim, layer by layer, within 4 sigma
  4. seam layers specifically match (they are the ones the stitching builds)
  5. decoded LER matches stim's, same matcher, within 3 sigma
  6. the composed observable is not degenerate and matches stim's marginal
"""
from __future__ import annotations

# Handle help before imports or environment-driven simulation setup.
if __name__ == "__main__":
    import sys as _cli_sys
    if any(arg in ("-h", "--help") for arg in _cli_sys.argv[1:]):
        print(__doc__ or "Environment-configured research utility.")
        print("\nConfiguration uses environment variables. See docs/REPRODUCING.md; set input and output paths explicitly.")
        raise SystemExit(0)


import os
import sys
from pathlib import Path

import numpy as np
import pymatching

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain_stitch as cs
import chain_windows as cw

D = int(os.environ.get("DISTANCE", "5"))
P = float(os.environ.get("P", "0.025"))
N = int(os.environ.get("N", "40000"))
fails = []


def check(ok, label, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""),
          flush=True)
    if not ok:
        fails.append(label)


def main():
    R, nb = D, cs.N_BLOCKS
    nl = nb * R + 1
    n_ch = (D - 1) * D
    s = cs.Sampler(D, p=P, q=P, p_readout=P, seed=12345)

    # --- 1 & 2: the layer algebra, one fault at a time -------------------
    M, sup, n_data, _ = cs.code_matrices(D)
    T = nl - 1
    for t in (1, R, R + 1, 2 * R, T):
        e = np.zeros((1, T, n_data), np.uint8); e[0, t - 1, 0] = 1
        m = np.zeros((1, T, n_ch), np.uint8)
        ce = (e @ M.T) & 1
        lay = np.zeros((1, nl, n_ch), np.uint8)
        lay[:, 0] = ce[:, 0] ^ m[:, 0]
        for i in range(1, T):
            lay[:, i] = ce[:, i] ^ m[:, i] ^ m[:, i - 1]
        fired = sorted(np.flatnonzero(lay[0].any(axis=1)))
        if fired != [t - 1]:
            check(False, f"1. data error round {t} -> layer {t-1}", str(fired)); break
    else:
        check(True, "1. a data error in round t fires exactly layer t-1")

    for t in (2, R, R + 1):
        e = np.zeros((1, T, n_data), np.uint8)
        m = np.zeros((1, T, n_ch), np.uint8); m[0, t - 1, 0] = 1
        ce = (e @ M.T) & 1
        lay = np.zeros((1, nl, n_ch), np.uint8)
        lay[:, 0] = ce[:, 0] ^ m[:, 0]
        for i in range(1, T):
            lay[:, i] = ce[:, i] ^ m[:, i] ^ m[:, i - 1]
        lay[:, T] = m[:, T - 1]
        fired = sorted(np.flatnonzero(lay[0].any(axis=1)))
        if fired != sorted({t - 1, t}):
            check(False, f"2. meas error round {t} -> layers {t-1},{t}", str(fired)); break
    else:
        check(True, "2. a measurement error at round t fires layers t-1 and t")

    # --- stitched sample, nothing postselected ---------------------------
    blocks = {k: np.stack([v for v in
              [s.blocks(N)[k] for _ in range(1)]], axis=1) for k in ()}  # placeholder
    bl = [s.blocks(N) for _ in range(nb)]
    blocks = {k: np.stack([b[k] for b in bl], axis=1) for k in bl[0]}
    sm = [s.seams(N) for _ in range(nb)]
    seams = {k: np.stack([x[k] for x in sm], axis=1) for k in sm[0]}
    ro = s.readout(N)
    vol, obs = cs.assemble(D, blocks, seams, ro)

    # --- stim reference ---------------------------------------------------
    chain = cw.build_chain(D, p=P, q=P, p_readout=P)
    sdet, sobs = chain.compile_detector_sampler(seed=999).sample(N, separate_observables=True)
    svol = sdet.astype(np.uint8).reshape(N, nl, D - 1, D)
    sobs = sobs[:, 0].astype(np.uint8)

    # --- 3 & 4: per-layer firing profile ---------------------------------
    # sigma is measured from the per-shot layer means, NOT assumed binomial: the
    # n_ch checks inside a layer share data errors and are not independent, and
    # this is a TWO-sample comparison, so both variances enter.
    xa = vol.reshape(N, nl, n_ch).mean(axis=2)
    xb = svol.reshape(N, nl, n_ch).mean(axis=2)
    a, b = xa.mean(axis=0), xb.mean(axis=0)
    sig = np.sqrt(xa.var(axis=0, ddof=1) / N + xb.var(axis=0, ddof=1) / N)
    z = (a - b) / np.maximum(sig, 1e-15)
    chi2 = float((z ** 2).sum())
    # 51 layers: max|z| ~ 3.0 by chance, so the bar is 4.5; chi2 has nl dof
    check(np.abs(z).max() < 4.5 and chi2 < nl + 4 * np.sqrt(2 * nl),
          "3. per-layer firing profile matches stim",
          f"max |z| = {np.abs(z).max():.2f} at layer {int(np.abs(z).argmax())}; "
          f"chi2 = {chi2:.1f} / {nl} dof")
    _, seam_idx = cw.window_map(D)
    zs = z[seam_idx]
    check(np.abs(zs).max() < 4.5, "4. seam layers match stim",
          f"max |z| = {np.abs(zs).max():.2f}; stitched {a[seam_idx].mean():.5f} "
          f"vs stim {b[seam_idx].mean():.5f}")

    # --- 5 & 6: decoded LER, same matcher ---------------------------------
    matcher = pymatching.Matching.from_detector_error_model(chain.detector_error_model())
    pa = matcher.decode_batch(vol.reshape(N, -1))[:, 0].astype(np.uint8)
    pb = matcher.decode_batch(svol.reshape(N, -1))[:, 0].astype(np.uint8)
    la, lb = (pa != obs).mean(), (pb != sobs).mean()
    sd = np.sqrt(la * (1 - la) / N + lb * (1 - lb) / N)
    check(abs(la - lb) < 3 * sd, "5. decoded chain LER matches stim",
          f"stitched {la:.5f} vs stim {lb:.5f}  ({abs(la-lb)/sd:.1f} sigma)")
    om, sm_ = obs.mean(), sobs.mean()
    check(abs(om - sm_) < 4 * np.sqrt(sm_ * (1 - sm_) / N) and 0.01 < om < 0.99,
          "6. composed observable matches stim's marginal",
          f"{om:.5f} vs {sm_:.5f}")

    print("\nALL CHECKS PASSED" if not fails else f"\nFAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
