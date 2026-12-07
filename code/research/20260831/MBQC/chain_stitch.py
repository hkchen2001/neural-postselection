"""Error-level sampler for the phenomenological model, and block/seam stitching.

Stim's detector sampler returns detectors and observables but not the underlying
error pattern, and the stitching needs three things it will not give up: the
measurement-error row of a block's first and last round (those feed the adjacent
HIDDEN seam layers), and the logical-support parity of a block's data errors.
So the noise is sampled here, in the same convention 20260824/build_circuit.py
compiles into stim, and `verify_against_stim` checks the two agree.

Convention (build_circuit.py lines 63-95):

    round t:   data error e_t  ->  A_t = A_{t-1} ^ e_t  ->  s_t = M A_t ^ m_t
    layer 0    = s_1                                       (absolute)
    layer i>0  = s_{i+1} ^ s_i = M e_{i+1} ^ m_{i+1} ^ m_i (difference)
    layer T    = M r ^ m_T                                 (readout)
    observable = support_parity(A_T ^ r)

Every layer i>0 has ONE data-error round and TWO measurement rows wherever it
sits, and the accumulated error cancels -- which is why a block's visible volume
is independent of everything before it, and why blocks stitch exactly.

Slicing (see chain_windows): seam k = round kR+1, block k = rounds kR+2..(k+1)R.
A block therefore owns m of its preceding seam round, because its first visible
layer (index kR+1) contains m_{kR+1}.  The seam's DATA error is all that is left
free, and it reaches only the hidden layer kR and the observable.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import chain_windows as cw

N_BLOCKS = cw.N_BLOCKS


def code_matrices(d: int):
    """(M, support, n_data, n_checks): M[check, qubit] = 1 iff qubit touches check."""
    checks_of_qubit, logical_support, n_checks = cw._bc.code_layout(d)
    n_data = len(checks_of_qubit)
    M = np.zeros((n_checks, n_data), dtype=np.uint8)
    for qi, checks in enumerate(checks_of_qubit):
        for c in checks:
            M[c, qi] ^= 1
    sup = np.zeros(n_data, dtype=np.uint8)
    sup[list(logical_support)] = 1
    return M, sup, n_data, n_checks


def _parity(M, e):
    """e: (n, rounds, n_data) or (n, n_data) -> check parities, mod 2."""
    return (e @ M.T) & 1


class Sampler:
    def __init__(self, d, p=0.025, q=0.025, p_readout=0.025, seed=0):
        self.d, self.p, self.q, self.ro = d, p, q, p_readout
        self.M, self.sup, self.n_data, self.n_checks = code_matrices(d)
        self.rng = np.random.default_rng(seed)

    # ---- one block: d-1 data rounds + its own d-1 m rows + the seam's m row ----
    def blocks(self, n: int):
        d, R = self.d, self.d
        e = (self.rng.random((n, R - 1, self.n_data)) < self.p).astype(np.uint8)
        m = (self.rng.random((n, R, self.n_checks)) < self.q).astype(np.uint8)
        # m[:,0] is the SEAM round's measurement row; m[:,1:] are the block's own
        ce = _parity(self.M, e)                      # (n, R-1, n_checks)
        vis = ce ^ m[:, 1:] ^ m[:, :-1]              # layer kR+1 .. (k+1)R-1
        return {
            "vis": vis.reshape(n, R - 1, d - 1, d),
            "m_seam": m[:, 0],                       # feeds the hidden layer kR
            "m_last": m[:, -1],                      # feeds the hidden layer (k+1)R
            # logical-support parity of this block's data errors, over its rounds
            "par": ((e @ self.sup).sum(axis=1) & 1).astype(np.uint8),
        }

    # ---- one seam: a single round's data error, never postselected ----
    def seams(self, n: int):
        e = (self.rng.random((n, self.n_data)) < self.p).astype(np.uint8)
        return {"cp": _parity(self.M, e), "par": ((e @ self.sup) & 1).astype(np.uint8)}

    # ---- the transversal readout ----
    def readout(self, n: int):
        r = (self.rng.random((n, self.n_data)) < self.ro).astype(np.uint8)
        return {"cp": _parity(self.M, r), "par": ((r @ self.sup) & 1).astype(np.uint8)}


def assemble(d, blocks, seams, ro):
    """blocks: dict of arrays shaped (n, 10, ...); seams (n, 10, ...); ro (n, ...).

    -> (volume (n, 10R+1, d-1, d) uint8, observable (n,) uint8)
    """
    R, nb = d, N_BLOCKS
    n = blocks["vis"].shape[0]
    nl = nb * R + 1
    n_checks = (d - 1) * d
    vol = np.zeros((n, nl, n_checks), dtype=np.uint8)

    for k in range(nb):
        # hidden seam layer kR
        prev_last = blocks["m_last"][:, k - 1] if k > 0 else 0
        vol[:, k * R] = seams["cp"][:, k] ^ blocks["m_seam"][:, k] ^ prev_last
        # the d-1 visible layers
        vol[:, k * R + 1:(k + 1) * R] = blocks["vis"][:, k].reshape(n, R - 1, n_checks)
    # readout layer
    vol[:, nb * R] = ro["cp"] ^ blocks["m_last"][:, nb - 1]

    obs = (blocks["par"].sum(axis=1) + seams["par"].sum(axis=1) + ro["par"]) & 1
    return vol.reshape(n, nl, d - 1, d), obs.astype(np.uint8)
