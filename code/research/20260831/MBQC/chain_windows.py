"""10R-round logical-|0> chain (R = d) sliced into ten d-1-layer visible windows.

The circuit is 20260824/build_circuit.py with rounds = 10*d -- that file already
takes `rounds`, so nothing is reimplemented and nothing upstream is edited.

Detector volume is (10R+1, d-1, d).  Volume index i holds detector layer t = i+1
of the builder's numbering:

    i = 0            absolute first-round syndrome (deterministic at zero noise,
                     because |0> is a +1 eigenstate of every Z check)
    i = 1 .. 10R-1   ordinary round-to-round differences
    i = 10R          the noisy transversal readout layer

The slicing, in volume indices:

    block 0 :        0 .. R-1     (index 0 dropped -> R-1 = d-1 visible)
    block k>0:      kR+1 .. (k+1)R-1                   (d-1 visible)
    seams   :       kR for k = 1..9, plus index 10R (readout)   INVISIBLE

Ten blocks, each exactly d-1 visible layers -- the input width the R = d gates
were trained on.  The eleven invisible layers (index 0, nine seams, readout) plus
10*(d-1) visible layers account for all 10R+1 layers.

Invisibility is a constraint on the DECISION only.  The circuit is untouched: the
seam rounds still happen and still carry noise, and the decoder still sees every
detector.  Only the gate's input is masked -- the same rule as
drop_initial_layer / drop_final_layer, applied nine more times.
"""
from __future__ import annotations
from pathlib import Path

import sys

import numpy as np
import stim

REPO = str(Path(__file__).resolve().parents[2])
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import importlib.util
_spec = importlib.util.spec_from_file_location(
    "bc20260824", f"{REPO}/20260824/build_circuit.py")
_bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bc)

build_circuit = _bc.build_circuit
detector_shape = _bc.detector_shape

N_BLOCKS = 10


def chain_rounds(d: int) -> int:
    return N_BLOCKS * d


def window_map(d: int):
    """-> (blocks, seams).  blocks[k] = visible volume indices of block k."""
    R = d
    blocks = [list(range(1, R))]                       # index 0 dropped
    for k in range(1, N_BLOCKS):
        blocks.append(list(range(k * R + 1, (k + 1) * R)))
    seams = [0] + [k * R for k in range(1, N_BLOCKS)] + [N_BLOCKS * R]
    return blocks, seams


def build_chain(d: int, p: float = 0.025, q: float = 0.025,
                p_readout: float = 0.025) -> stim.Circuit:
    return build_circuit(d, rounds=chain_rounds(d), p=p, q=q, p_readout=p_readout)


def verify(d: int, p: float = 0.025) -> None:
    R, n_ch = d, (d - 1) * d
    nl = chain_rounds(d) + 1
    blocks, seams = window_map(d)

    # --- 1. the slicing is a partition of the volume, with the right widths ---
    flat = [i for b in blocks for i in b]
    assert len(blocks) == N_BLOCKS, len(blocks)
    assert all(len(b) == d - 1 for b in blocks), [len(b) for b in blocks]
    assert len(set(flat)) == len(flat), "blocks overlap"
    assert sorted(flat + seams) == list(range(nl)), "blocks + seams != volume"
    assert len(seams) == N_BLOCKS + 1
    print(f"  [PASS] 1. partition: {N_BLOCKS} blocks x {d - 1} visible layers "
          f"+ {len(seams)} seams = {nl} layers")

    # --- 2. the circuit has the volume the slicing assumes ---
    c = build_chain(d, p=p, q=p, p_readout=p)
    assert detector_shape(d, chain_rounds(d)) == (nl, d - 1, d)
    assert c.num_detectors == nl * n_ch, (c.num_detectors, nl * n_ch)
    print(f"  [PASS] 2. circuit: {c.num_detectors} detectors == "
          f"{nl} x {d - 1} x {d} ; rounds = {chain_rounds(d)} = 10d")

    # --- 3. zero noise is silent and the observable is deterministic ---
    c0 = build_chain(d, p=0.0, q=0.0, p_readout=0.0)
    det, obs = c0.compile_detector_sampler().sample(64, separate_observables=True)
    assert not det.any(), "noiseless circuit fires detectors"
    assert not obs.any(), "noiseless observable is not 0"
    print("  [PASS] 3. p=0: no detector fires, observable deterministic")

    # --- 4. a data error in round t flips exactly volume layer t-1 ---
    # The injection must stay PROBABILISTIC: a deterministic X is folded into
    # stim's reference sample and every detector then reads 0.  With X_ERROR(0.5)
    # the no-error branch is the reference, so the union of fired layers over
    # shots is exactly the set the error can flip.
    n_data = len(_bc.code_layout(d)[0])
    for t in (1, R, R + 1, 2 * R, nl - 2):
        src = build_chain(d, p=0.0, q=0.0, p_readout=0.0)
        inj, seen = stim.Circuit(), 0
        for line in src:
            if line.name == "MPP":
                seen += 1
                if seen == t:
                    inj.append("X_ERROR", [0], 0.5)
            inj.append(line)
        det, _ = inj.compile_detector_sampler().sample(400, separate_observables=True)
        fired = sorted(set(np.flatnonzero(det.any(axis=0)) // n_ch))
        assert fired == [t - 1], (t, fired)
        assert det.any(), f"injection at t={t} never fired"
    print("  [PASS] 4. data error before round t flips exactly volume layer t-1 "
          "(t = 1, R, R+1, 2R, last)")

    # --- 5. every seam is a real, noisy layer -- masking is not a circuit change ---
    det, _ = c.compile_detector_sampler().sample(20000, separate_observables=True)
    rate = det.reshape(-1, nl, n_ch).mean(axis=(0, 2))
    for k in range(1, N_BLOCKS):
        assert rate[k * R] > 0.01, (k, rate[k * R])
    print(f"  [PASS] 5. seams carry noise: layer firing rate "
          f"{rate[R]:.4f} (seam R) vs {rate[R + 1]:.4f} (first visible of block 1)")

    # --- 6. block 0 is the only one preceded by a fresh |0>: report the contrast ---
    print(f"  [note ] layer-0 firing {rate[0]:.4f} (absolute, fresh |0>) vs bulk "
          f"{rate[2:-1].mean():.4f}; readout layer {rate[-1]:.4f}")


if __name__ == "__main__":
    for d in (5, 7, 9):
        print(f"=== d = {d}  (R = d, {chain_rounds(d)} rounds + noisy readout) ===")
        verify(d)
        print()


# ---------------------------------------------------------------------------
# Chain volume -> one training-shaped detector row per block
# ---------------------------------------------------------------------------

def chain_to_rows(dets: np.ndarray, d: int) -> np.ndarray:
    """(n, 10R+1, d-1, d) chain volume -> (n, 10, R+1, d-1, d) per-block rows.

    Each row is a SYNTHETIC single-block volume of exactly the shape the R = d
    trainer stored: the block's d-1 visible layers are written into positions
    1 .. R-1, and the two boundary positions 0 and R are left ZERO.  Those two
    positions are the ones the checkpoint's drop_initial_layer /
    drop_final_layer remove, so what the model finally sees is the visible
    layers and nothing else -- the mask is enforced by construction rather than
    by remembering to apply it.

    The row is then handed to the TRAINING loader's own ``_materialize_batch``
    (see windows_to_tensor), so the volume -> tensor transform is never
    reimplemented here.
    """
    R = d
    n = dets.shape[0]
    blocks, _ = window_map(d)
    rows = np.zeros((n, N_BLOCKS, R + 1, d - 1, d), dtype=np.uint8)
    for k, vis in enumerate(blocks):
        assert len(vis) == R - 1
        rows[:, k, 1:R] = dets[:, vis]
    return rows
