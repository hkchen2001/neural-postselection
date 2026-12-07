"""Dataset and DataLoader helpers for neural-postselection ``.npz`` files.

The cluster-format files (``20260521/data/d{d}_p{p}_q{q}_ID{i}.npz``) store the
syndrome tensor bit-packed: ``syndromes_packed`` (shots, bytes_per_shot) +
``syndromes_shape`` (4,). A legacy unpacked ``syndromes`` array is still
supported for the smoke-test files written by ``generate_dataset.py``.

The DataLoader path is the recommended interface — it shards files across
workers so a multi-CPU SLURM allocation actually feeds the GPU. The older
single-process ``iter_npz_batches`` helper is retained for ad-hoc scripts.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


# ---------------------------------------------------------------------------
# Path/metadata utilities
# ---------------------------------------------------------------------------


def expand_paths(patterns: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            paths.extend(Path(match) for match in matches)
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
    """Pick a DataLoader worker count from the SLURM allocation when present."""
    value = os.environ.get("SLURM_CPUS_PER_TASK")
    if value is None:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        return 0


# ---------------------------------------------------------------------------
# Single-file shard
# ---------------------------------------------------------------------------


@dataclass
class _ShardArrays:
    packed: np.ndarray | None
    unpacked: np.ndarray | None
    sample_shape: tuple[int, ...]
    bits_per_shot: int
    y_correct: np.ndarray
    y_real_correct: np.ndarray | None
    ea_gap: np.ndarray | None


def _load_shard(path: Path, target_key: str) -> _ShardArrays:
    with np.load(path, allow_pickle=False) as data:
        if "syndromes_packed" in data and "syndromes_shape" in data:
            packed = np.array(data["syndromes_packed"], copy=True)
            shape = tuple(int(x) for x in data["syndromes_shape"])
            if len(shape) != 4:
                raise ValueError(f"{path}: expected syndromes_shape length 4, got {shape}")
            sample_shape = shape[1:]
            bits_per_shot = int(np.prod(sample_shape))
            unpacked = None
        elif "syndromes" in data:
            unpacked = np.asarray(data["syndromes"], dtype=np.uint8)
            sample_shape = unpacked.shape[1:]
            bits_per_shot = int(np.prod(sample_shape))
            packed = None
        else:
            raise KeyError(
                f"{path}: dataset must contain syndromes or "
                "syndromes_packed/syndromes_shape",
            )

        if target_key not in data:
            raise KeyError(f"{path} does not contain target key {target_key!r}")
        y_correct = np.asarray(data[target_key], dtype=np.float32)
        y_real_correct = (
            np.asarray(data["y_real_correct"], dtype=np.float32)
            if "y_real_correct" in data
            else None
        )
        ea_gap = (
            np.asarray(data["ea_gap"], dtype=np.float32) if "ea_gap" in data else None
        )

    return _ShardArrays(
        packed=packed,
        unpacked=unpacked,
        sample_shape=tuple(int(x) for x in sample_shape),
        bits_per_shot=bits_per_shot,
        y_correct=y_correct,
        y_real_correct=y_real_correct,
        ea_gap=ea_gap,
    )


def _materialize_batch(
    arrays: _ShardArrays,
    indices: np.ndarray,
    path: Path,
    drop_final_layer: bool = False,
    pf_bulk: bool = False,
    drop_initial_layer: bool = False,
) -> dict[str, torch.Tensor | str]:
    if arrays.packed is not None:
        packed = arrays.packed[indices]
        unpacked = np.unpackbits(packed, axis=1, count=arrays.bits_per_shot)
        x_np = unpacked.reshape((len(indices),) + arrays.sample_shape)
    else:
        assert arrays.unpacked is not None
        x_np = arrays.unpacked[indices]
    if pf_bulk:
        # First R layers of the PERFECT-FINAL record, derived from the real
        # one: the final layer's only fault source is round-R measurement
        # errors, each of which also flips the same check in layer R, so
        # pf[R] = real[R] ^ real[R+1] and pf[1..R-1] = real[1..R-1]
        # (verified shot-for-shot against a generate_dataset run, 20260731).
        x_np = x_np.copy()
        x_np[:, -2] ^= x_np[:, -1]
        x_np = x_np[:, :-1]
    elif drop_final_layer:
        # Withhold the final detector layer (t = R): input becomes the R
        # syndrome-round layers only, the logical-zero analogue of bell3d's
        # structurally-hidden readout layer.
        x_np = x_np[:, :-1]
    if drop_initial_layer:
        # Withhold the first detector layer (time-1 round, where preparation
        # faults surface directly). Composes with the final-layer variants
        # above: with drop_final_layer this leaves the bulk layers only.
        x_np = x_np[:, 1:]

    x = torch.from_numpy(np.ascontiguousarray(x_np)).to(torch.float32).unsqueeze(1)
    out: dict[str, torch.Tensor | str] = {
        "syndromes": x,
        "y_correct": torch.from_numpy(arrays.y_correct[indices].copy()),
        "source": str(path),
    }
    if arrays.y_real_correct is not None:
        out["y_real_correct"] = torch.from_numpy(arrays.y_real_correct[indices].copy())
    if arrays.ea_gap is not None:
        out["ea_gap"] = torch.from_numpy(arrays.ea_gap[indices].copy())
    return out


# ---------------------------------------------------------------------------
# IterableDataset + DataLoader factory
# ---------------------------------------------------------------------------


class SyndromeIterableDataset(IterableDataset):
    """Yields pre-batched dicts from a list of .npz files.

    With ``num_workers > 0`` each worker takes a disjoint slice of the file
    list (stride = num_workers). This is the only way to keep a single GPU fed
    when each file is ~200 MB and the per-batch unpack is too cheap to need
    its own worker.
    """

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        batch_size: int,
        shuffle_files: bool,
        shuffle_samples: bool,
        seed: int,
        target_key: str = "y_correct",
        drop_final_layer: bool = False,
        pf_bulk: bool = False,
        drop_initial_layer: bool = False,
    ) -> None:
        super().__init__()
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.paths: list[Path] = [Path(p) for p in paths]
        self.batch_size = batch_size
        self.shuffle_files = shuffle_files
        self.shuffle_samples = shuffle_samples
        self.seed = seed
        self.target_key = target_key
        self.drop_final_layer = drop_final_layer
        self.pf_bulk = pf_bulk
        self.drop_initial_layer = drop_initial_layer
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Update epoch index so shuffling differs across epochs."""
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor | str]]:
        info = get_worker_info()
        if info is None:
            worker_id, num_workers = 0, 1
        else:
            worker_id, num_workers = info.id, info.num_workers

        # The file shuffle MUST be identical across workers so the stride
        # below is a clean disjoint partition of the file list. Folding
        # worker_id into a single combined rng (as before) makes each worker
        # permute differently, so the union of per-worker slices neither
        # covers every file nor stays duplicate-free (with 8 workers, ~1/3 of
        # files were missed and ~1/4 double-counted per epoch). Use a
        # worker-independent rng for the file order, and a separate
        # worker-dependent rng for the per-file sample shuffle.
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
            n_shots = shard.y_correct.shape[0]
            sample_order = np.arange(n_shots)
            if self.shuffle_samples:
                rng.shuffle(sample_order)
            for start in range(0, n_shots, self.batch_size):
                indices = sample_order[start : start + self.batch_size]
                yield _materialize_batch(
                    shard, indices, path,
                    drop_final_layer=self.drop_final_layer,
                    pf_bulk=self.pf_bulk,
                    drop_initial_layer=self.drop_initial_layer,
                )


def build_dataloader(
    paths: Sequence[Path],
    *,
    batch_size: int,
    shuffle_files: bool,
    shuffle_samples: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
    target_key: str = "y_correct",
    prefetch_factor: int | None = 2,
    drop_final_layer: bool = False,
    pf_bulk: bool = False,
    drop_initial_layer: bool = False,
) -> DataLoader:
    dataset = SyndromeIterableDataset(
        paths,
        batch_size=batch_size,
        shuffle_files=shuffle_files,
        shuffle_samples=shuffle_samples,
        seed=seed,
        target_key=target_key,
        drop_final_layer=drop_final_layer,
        pf_bulk=pf_bulk,
        drop_initial_layer=drop_initial_layer,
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


# ---------------------------------------------------------------------------
# Legacy in-process iterator (used by ad-hoc scripts that bypass DataLoader)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Batch:
    syndromes: torch.Tensor
    y_correct: torch.Tensor
    y_real_correct: torch.Tensor | None
    ea_gap: torch.Tensor | None
    source: Path


def iter_npz_batches(
    paths: Sequence[Path],
    *,
    batch_size: int,
    shuffle_files: bool,
    shuffle_samples: bool,
    seed: int,
    device: torch.device,
    target_key: str = "y_correct",
) -> Iterator[Batch]:
    """Single-process iterator. Each file is loaded once into RAM."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    rng = np.random.default_rng(seed)
    file_order = np.arange(len(paths))
    if shuffle_files:
        rng.shuffle(file_order)
    for fi in file_order:
        path = Path(paths[int(fi)])
        shard = _load_shard(path, target_key)
        n = shard.y_correct.shape[0]
        sample_order = np.arange(n)
        if shuffle_samples:
            rng.shuffle(sample_order)
        for start in range(0, n, batch_size):
            indices = sample_order[start : start + batch_size]
            batch = _materialize_batch(shard, indices, path)
            yield Batch(
                syndromes=batch["syndromes"].to(device=device, non_blocking=False),
                y_correct=batch["y_correct"].to(device=device, non_blocking=False),
                y_real_correct=(
                    batch["y_real_correct"].to(device=device)
                    if "y_real_correct" in batch
                    else None
                ),
                ea_gap=(
                    batch["ea_gap"].to(device=device) if "ea_gap" in batch else None
                ),
                source=path,
            )
