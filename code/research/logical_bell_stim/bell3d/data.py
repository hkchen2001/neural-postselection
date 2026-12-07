"""Dataset helpers for 3D Bell ``bell3d_online_*.npz`` files.

Streams the bit-packed records written by ``bell3d/generate_online_data.py``
and yields the ONLINE student's input: the **measured syndrome volume only**.
The stored record is ``[A rounds | B rounds | readout syndrome]``; this loader
unpacks only the first ``2 * rounds * n_checks`` bits — the trailing readout
syndrome (the perfect final layer) is structurally withheld, the 3D analogue
of the 2D ``even1`` gate slicing away the even2 readout channel.

    inputs  float32 (batch, 2, rounds, d+1, d+1)   ch0 = patch A, ch1 = patch B
    y       int64   (batch,)                        mwpm_agree in {0, 1}

Each round's ``n_checks`` raw bits are scattered onto the compact
``(d+1) x (d+1)`` even-coordinate grid at the checks' natural positions (all
measurement qubits sit at even stim coords; the X/Z checkerboard makes the
combination collision-free — asserted at layout build). The raw per-patch bits
are ~50% random (gauge of the entangled pair); the deterministic signal lives
in cross-patch (round 1) and temporal (round r vs r-1) parities, which the
first conv can form because the patches are separate channels and rounds are
the depth axis.

File/worker sharding, epoch shuffling and the DataLoader wrapper mirror
``offline/data.py`` (single worker on MIG takes all files; multi-worker takes
a disjoint stride of the worker-independent file shuffle).
"""

from __future__ import annotations

import glob
import json
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from standard_bell import patch_layout  # noqa: E402

__all__ = [
    "Bell3DIterableDataset",
    "build_bell3d_dataloader",
    "default_num_workers",
    "expand_paths",
    "read_metadata",
]


def expand_paths(patterns: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(pattern)))
        if matches:
            paths.extend(Path(m) for m in matches)
        else:
            path = Path(pattern)
            if path.exists():
                paths.append(path)
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    if not unique:
        raise FileNotFoundError(f"no dataset files matched: {patterns}")
    return unique


def read_metadata(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        if "metadata_json" not in data:
            return {}
        raw = data["metadata_json"]
        text = str(raw.item() if raw.shape == () else raw)
    return json.loads(text)


def default_num_workers() -> int:
    value = os.environ.get("SLURM_CPUS_PER_TASK")
    if value is None:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        return 0


@dataclass(frozen=True)
class Bell3DGridLayout:
    distance: int
    rounds: int
    n_checks: int
    grid_width: int  # d + 1
    cell_index: np.ndarray  # (n_checks,) flat index into the (d+1)^2 grid


@lru_cache(maxsize=None)
def get_grid_layout(distance: int, rounds: int) -> Bell3DGridLayout:
    layout = patch_layout(distance=distance, rounds=rounds)
    width = distance + 1
    cells = []
    for q in layout.measurement_qubits:
        x, y = layout.qubit_coords[q]
        if x % 2 or y % 2:
            raise AssertionError(f"measurement qubit {q} at odd coord ({x},{y})")
        cells.append((x // 2) * width + (y // 2))
    cell_index = np.asarray(cells, dtype=np.int64)
    if len(np.unique(cell_index)) != len(cell_index):
        raise AssertionError("even-grid cell collision between checks")
    if cell_index.max() >= width * width:
        raise AssertionError("check coordinate outside the (d+1) grid")
    return Bell3DGridLayout(
        distance=distance,
        rounds=rounds,
        n_checks=layout.num_checks_per_round,
        grid_width=width,
        cell_index=cell_index,
    )


INPUT_FORMATS = ("raw", "detectors")


def detector_volume(bits: np.ndarray) -> np.ndarray:
    """Gauge-free detector view of a raw (batch, 2, R, n_checks) record volume.

    Mirrors the circuit's VISIBLE detector structure (readout layer excluded):
    layer t=1 holds the cross-patch seam parity A(c,1) ^ B(c,1) — placed in
    BOTH channels, it is the shared boundary condition of the two diff
    stacks — and layers t>=2 hold the per-patch time differences
    P(c,t) ^ P(c,t-1). The per-shot random gauge of the entangled pair
    cancels in every entry (identically zero at p=0), the 3D analogue of the
    20260703 even1 joint-parity input.
    """
    det = np.empty_like(bits)
    seam = bits[:, 0, 0] ^ bits[:, 1, 0]
    det[:, 0, 0] = seam
    det[:, 1, 0] = seam
    det[:, :, 1:] = bits[:, :, 1:] ^ bits[:, :, :-1]
    return det


@dataclass
class _ShardArrays:
    packed: np.ndarray
    bits_per_shot: int
    y: np.ndarray
    layout: Bell3DGridLayout


def _load_shard(path: Path, target_key: str) -> _ShardArrays:
    metadata = read_metadata(path)
    if "distance" not in metadata or "rounds" not in metadata:
        raise KeyError(f"{path}: metadata_json must record distance and rounds")
    layout = get_grid_layout(int(metadata["distance"]), int(metadata["rounds"]))

    with np.load(path, allow_pickle=False) as data:
        if "raw_records_packed" not in data or "raw_records_shape" not in data:
            raise KeyError(f"{path}: expected raw_records_packed/raw_records_shape")
        packed = np.array(data["raw_records_packed"], copy=True)
        shape = tuple(int(x) for x in data["raw_records_shape"])
        if len(shape) != 2:
            raise ValueError(f"{path}: expected raw_records_shape length 2, got {shape}")
        bits_per_shot = shape[1]
        expected = (2 * layout.rounds + 2) * layout.n_checks
        if bits_per_shot != expected:
            raise ValueError(
                f"{path}: {bits_per_shot} record bits per shot but bell3d layout "
                f"for d={layout.distance} r={layout.rounds} expects {expected}",
            )
        if target_key not in data:
            raise KeyError(f"{path} does not contain target key {target_key!r}")
        y = np.asarray(data[target_key], dtype=np.int64)

    return _ShardArrays(
        packed=packed, bits_per_shot=bits_per_shot, y=y, layout=layout,
    )


def _materialize_batch(
    arrays: _ShardArrays, indices: np.ndarray, path: Path,
    input_format: str = "raw",
) -> dict[str, torch.Tensor | str]:
    lay = arrays.layout
    n, r, w = lay.n_checks, lay.rounds, lay.grid_width
    measured_bits = 2 * r * n
    # Unpack ONLY the measured volume; the trailing readout-syndrome bits (the
    # perfect final layer) never enter the input tensor.
    flat = np.unpackbits(arrays.packed[indices], axis=1, count=measured_bits)
    bits = flat.reshape(len(indices), 2, r, n)
    if input_format == "detectors":
        bits = detector_volume(bits)
    bits = bits.astype(np.float32)

    dense = np.zeros((len(indices), 2, r, w * w), dtype=np.float32)
    dense[:, :, :, lay.cell_index] = bits
    x = torch.from_numpy(dense.reshape(len(indices), 2, r, w, w))
    return {
        "inputs": x,
        "y": torch.from_numpy(arrays.y[indices].copy()),
        "source": str(path),
    }


class Bell3DIterableDataset(IterableDataset):
    """Yields pre-batched dicts of measured volumes + mwpm_agree targets."""

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        batch_size: int,
        shuffle_files: bool,
        shuffle_samples: bool,
        seed: int,
        target_key: str = "mwpm_agree",
        input_format: str = "raw",
    ) -> None:
        super().__init__()
        if input_format not in ("raw", "detectors"):
            raise ValueError(f"unknown input_format {input_format!r}")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.paths: list[Path] = [Path(p) for p in paths]
        self.batch_size = batch_size
        self.shuffle_files = shuffle_files
        self.shuffle_samples = shuffle_samples
        self.seed = seed
        self.target_key = target_key
        self.input_format = input_format
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor | str]]:
        info = get_worker_info()
        if info is None:
            worker_id, num_workers = 0, 1
        else:
            worker_id, num_workers = info.id, info.num_workers

        # File shuffle is worker-independent so the stride is a clean partition.
        file_rng = np.random.default_rng(
            (self.seed * 1_000_003 + self._epoch * 7919) & 0xFFFFFFFF,
        )
        file_order = np.arange(len(self.paths))
        if self.shuffle_files:
            file_rng.shuffle(file_order)
        my_files = file_order[worker_id::num_workers]

        rng = np.random.default_rng(
            (self.seed * 1_000_003 + self._epoch * 7919 + (worker_id + 1) * 2_654_435_761)
            & 0xFFFFFFFF,
        )

        for fi in my_files:
            path = self.paths[int(fi)]
            shard = _load_shard(path, self.target_key)
            n_shots = shard.y.shape[0]
            sample_order = np.arange(n_shots)
            if self.shuffle_samples:
                rng.shuffle(sample_order)
            for start in range(0, n_shots, self.batch_size):
                indices = sample_order[start : start + self.batch_size]
                yield _materialize_batch(shard, indices, path, self.input_format)


def build_bell3d_dataloader(
    paths: Sequence[Path],
    *,
    batch_size: int,
    shuffle_files: bool,
    shuffle_samples: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
    target_key: str = "mwpm_agree",
    input_format: str = "raw",
    prefetch_factor: int | None = 2,
) -> DataLoader:
    dataset = Bell3DIterableDataset(
        paths,
        batch_size=batch_size,
        shuffle_files=shuffle_files,
        shuffle_samples=shuffle_samples,
        seed=seed,
        target_key=target_key,
        input_format=input_format,
    )
    kwargs: dict = dict(
        batch_size=None,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = prefetch_factor or 2
    return DataLoader(dataset, **kwargs)
