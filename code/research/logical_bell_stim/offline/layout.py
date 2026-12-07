"""Spatial embedding layout for the OFFLINE logical-Bell decoder (2D + channels).

The offline Bell record is a *single* snapshot, not a spacetime volume: the
generator runs **one** round of syndrome extraction and stores, per shot, the
final **measured** stabilizer syndrome and the **readout-derived** stabilizer
syndrome (the noiseless final data readout XOR-reduced onto each check's support;
see ``logical_bell_stim/standard_bell.py``). So the natural learning input is a
**2D image** over the rotated-code coordinate grid ``(y, x)`` with the remaining
degrees of freedom carried as **local channels**:

    grid shape = (C, W, W)         W = 2*d + 1 (Stim rotated-code coord span)
    C = layer x basis x patch = 2 x 2 x 2 = 8

    channel c = (layer*2 + basis)*2 + patch
      layer: 0 = measured syndrome, 1 = readout-derived syndrome
      basis: 0 = X,                 1 = Z
      patch: 0 = A,                 1 = B

This reproduces the generator's ``structured_records`` tensor
``(layer, basis, y, x, patch)`` after collapsing ``(layer, basis, patch)`` into
the channel axis (verified bit-for-bit against a stored ``structured_records``).
Cluster training files only keep the bit-packed flat ``raw_records`` (the
redundant ``structured_records`` is dropped by repack), so this module provides
the flat-record -> grid scatter mapping the dataloader needs.

The mapping depends only on ``(distance, rounds)`` and the Stim circuit
generator; it is cached as a small ``.npz`` in ``layouts/`` next to this file so
the GPU training environment never has to re-run Stim.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LAYOUT_DIR = Path(__file__).resolve().parent / "layouts"

# Local-channel axis sizes, in the order they are collapsed into ``C``.
NUM_LAYERS = 2   # 0 = measured syndrome, 1 = readout-derived syndrome
NUM_BASES = 2    # 0 = X, 1 = Z
NUM_PATCHES = 2  # 0 = A, 1 = B
NUM_CHANNELS = NUM_LAYERS * NUM_BASES * NUM_PATCHES  # = 8


def channel_index(layer: int, basis: int, patch: int) -> int:
    return (layer * NUM_BASES + basis) * NUM_PATCHES + patch


@dataclass(frozen=True)
class Layout:
    distance: int
    rounds: int
    grid_shape: tuple[int, int, int]    # (C, H, W) = (8, 2d+1, 2d+1)
    flat_index: np.ndarray              # int64 [M]: raw-record bit j -> c*H*W + y*W + x

    @property
    def num_record_bits(self) -> int:
        return int(self.flat_index.size)


def layout_path(distance: int, rounds: int) -> Path:
    return LAYOUT_DIR / f"layout_d{distance}_r{rounds}.npz"


def compute_layout(distance: int, rounds: int) -> Layout:
    """Build the flat-record -> 2D-grid scatter mapping from Stim geometry."""
    stim_dir = str(Path(__file__).resolve().parents[1])
    if stim_dir not in sys.path:
        sys.path.insert(0, stim_dir)
    from standard_bell import patch_layout  # noqa: PLC0415

    pl = patch_layout(distance=distance, rounds=rounds)
    width = pl.width
    x_checks = set(pl.x_check_qubits)

    def cell(layer: int, basis: int, patch: int, qubit: int) -> int:
        x, y = pl.qubit_coords[qubit]
        if not (0 <= x < width and 0 <= y < width):
            raise ValueError("qubit coordinate falls outside the (2d+1)^2 grid")
        return channel_index(layer, basis, patch) * (width * width) + y * width + x

    # raw_records bit order (see standard_bell.sample_offline_shot): four blocks
    # of num_checks_per_round bits, each in measurement_qubits order, at check
    # coordinates. The check's basis (X/Z) places it in the right channel; the
    # readout-syndrome layer only populates patch-A X-checks and patch-B Z-checks
    # (each patch read in its own memory basis; the other check entries are zero),
    # exactly matching structured_records.
    #   [ measured_syndrome_A, measured_syndrome_B,    -> layer 0, patch A / B
    #     readout_syndrome_A,  readout_syndrome_B ]     -> layer 1, patch A / B
    flat = np.empty(pl.num_record_bits, dtype=np.int64)
    idx = 0
    for layer in range(NUM_LAYERS):                        # 0 = measured, 1 = readout-derived
        for patch in range(NUM_PATCHES):                   # A then B
            for q in pl.measurement_qubits:
                basis = 0 if q in x_checks else 1          # X-check -> 0, Z-check -> 1
                flat[idx] = cell(layer, basis, patch, q)
                idx += 1
    if idx != pl.num_record_bits:
        raise RuntimeError(f"mapped {idx} bits but record has {pl.num_record_bits}")
    if len(np.unique(flat)) != len(flat):
        raise ValueError("two record bits mapped to the same grid cell")

    return Layout(
        distance=distance,
        rounds=rounds,
        grid_shape=(NUM_CHANNELS, width, width),
        flat_index=flat,
    )


def save_layout(layout: Layout, path: Path | None = None) -> Path:
    path = layout_path(layout.distance, layout.rounds) if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")  # .npz suffix so savez doesn't append one
    np.savez_compressed(
        tmp,
        distance=np.int64(layout.distance),
        rounds=np.int64(layout.rounds),
        grid_shape=np.asarray(layout.grid_shape, dtype=np.int64),
        flat_index=layout.flat_index,
    )
    os.replace(tmp, path)
    return path


def load_layout(path: Path) -> Layout:
    with np.load(path, allow_pickle=False) as data:
        return Layout(
            distance=int(data["distance"]),
            rounds=int(data["rounds"]),
            grid_shape=tuple(int(x) for x in data["grid_shape"]),
            flat_index=np.asarray(data["flat_index"], dtype=np.int64),
        )


def get_layout(distance: int, rounds: int) -> Layout:
    """Load the cached layout, computing (and caching) it via Stim on a miss."""
    path = layout_path(distance, rounds)
    if path.exists():
        return load_layout(path)
    layout = compute_layout(distance, rounds)
    save_layout(layout, path)
    return layout


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Precompute offline Bell layout caches.")
    parser.add_argument("-d", "--distances", default="5,7,9,11")
    parser.add_argument("-r", "--rounds", type=int, default=None, help="default: rounds=d")
    args = parser.parse_args()
    for text in args.distances.split(","):
        d = int(text)
        rounds = d if args.rounds is None else args.rounds
        layout = compute_layout(d, rounds)
        path = save_layout(layout)
        print(
            f"d={d} rounds={rounds}: M={layout.num_record_bits} "
            f"grid={layout.grid_shape} -> {path}",
        )


if __name__ == "__main__":
    main()
