"""Exact visible-bulk preprocessing + detector-count binning (shared by every stage).

The visible input is what the gate sees: the (R+1)-layer detector volume with
layer 0 and layer R dropped, i.e. the SAME transform the training loader
applies with --drop-initial-layer --drop-final-layer.  Everything here works on
the FULL packed record (all R+1 layers) so the stored dataset stays loader-
compatible; the visible view is derived, never stored.

Bins are on the number of detector events in the visible bulk:

    bin 0 : count == 0           (the EMPTY bulk -- counted, never buffered)
    bin 1 : 1-2
    bin 2 : 3-4
    bin 3 : 5-8
    bin 4 : 9-16
    bin 5 : > 16

`BIN_UPPER` lists the inclusive upper edge of bins 0..4; the last bin is open.
Override with BINS="0,2,4,8,16" (upper edges) to re-cut.
"""
from __future__ import annotations

import os

import numpy as np

DEFAULT_UPPER = (0, 2, 4, 8, 16)
BIN_UPPER = tuple(int(x) for x in os.environ.get("BINS", ",".join(map(str, DEFAULT_UPPER))).split(","))
N_BINS = len(BIN_UPPER) + 1


def bin_labels(upper=BIN_UPPER):
    lab, lo = [], 0
    for u in upper:
        lab.append(f"{lo}" if lo == u else f"{lo}-{u}")
        lo = u + 1
    lab.append(f">{upper[-1]}")
    return lab


def full_shape(d: int) -> tuple[int, int, int]:
    """(R+1, d-1, d) detector layout of the 20260824 records, R = d."""
    return (d + 1, d - 1, d)


def unpack(packed: np.ndarray, d: int) -> np.ndarray:
    """(n, nbytes) uint8 -> (n, R+1, d-1, d) uint8."""
    sh = full_shape(d)
    return np.unpackbits(packed, axis=1, count=int(np.prod(sh))).reshape((len(packed),) + sh)


def pack(full: np.ndarray) -> np.ndarray:
    return np.packbits(full.reshape(len(full), -1), axis=1)


def visible(full: np.ndarray) -> np.ndarray:
    """(n, R+1, d-1, d) -> (n, R-1, d-1, d): drop layer 0 and layer R."""
    return full[:, 1:-1]


def visible_count(full: np.ndarray) -> np.ndarray:
    return visible(full).reshape(len(full), -1).sum(axis=1).astype(np.int32)


def bin_of(count: np.ndarray, upper=BIN_UPPER) -> np.ndarray:
    return np.searchsorted(np.asarray(upper), count, side="left").astype(np.uint8)


_MUL = np.uint64(0x9E3779B97F4A7C15)


def visible_hash(full: np.ndarray) -> np.ndarray:
    """64-bit hash of the visible bits (distinct-pattern counting; collisions ~1e-19/pair)."""
    v = np.packbits(visible(full).reshape(len(full), -1), axis=1).astype(np.uint64)
    h = np.full(len(full), 0xCBF29CE484222325, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(v.shape[1]):
            h = (h ^ v[:, j]) * _MUL
            h ^= h >> np.uint64(29)
    return h
