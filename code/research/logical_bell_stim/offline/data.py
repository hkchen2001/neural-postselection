"""Dataset and DataLoader helpers for offline logical-Bell ``.npz`` files.

Two access paths are provided:

* ``build_dataloader`` (recommended, used by ``train.py``) — a streaming
  ``IterableDataset`` over a list of ``.npz`` files. Each shot's flat measurement
  record (``raw_records`` unpacked, or the bit-packed ``raw_records_packed`` +
  ``raw_records_shape`` pair) is scattered into the dense 8-channel grid via the
  cached coordinate layout (see ``layout.py``), then reduced by
  ``_materialize_batch`` to one of two model inputs selected by ``input_repr``:

    - ``"bell4"`` (default): **4 channels on the full ``(2d+1)`` grid** —
      measured joint parities ``S_A^X xor S_B^X`` / ``S_A^Z xor S_B^Z`` and the
      native-basis readout syndromes ``S_A^X`` / ``S_B^Z``, one per channel.
    - ``"even2"``: **2 channels on the compact ``(d+1)`` even-coordinate grid**,
      with X and Z checks COMBINED into one grid at their natural positions
      (they occupy disjoint cells, so the merge is lossless), and the two
      channels being the record layers — ch0 measured (joint X at X-cells, joint
      Z at Z-cells), ch1 readout (``S_A^X`` at X-cells, ``S_B^Z`` at Z-cells).
      Every detector sits at even ``(y, x)``, so subsampling to even coordinates
      drops only always-empty data-qubit rows/cols: ~3.5x fewer pixels than
      ``bell4`` and adjacent checks become 1 cell apart (true 3x3-conv locality).

  The target is the four-class ``label``. Files are sharded across DataLoader
  workers so a multi-CPU allocation actually feeds the GPU, mirroring
  ``logical_0_stim/offline/data.py``.

* ``BellOfflineDataset`` — a simple in-memory dataset over the stored
  ``structured_records`` tensor, kept for small samples / tests (the large
  cluster files drop ``structured_records`` during repack, so use the streaming
  path for those).
"""

from __future__ import annotations

import glob
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from layout import Layout, channel_index, get_layout  # type: ignore
else:
    from .layout import Layout, channel_index, get_layout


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
# Streaming raw-record shard (canonical path)
# ---------------------------------------------------------------------------


@dataclass
class _ShardArrays:
    packed: np.ndarray | None
    unpacked: np.ndarray | None
    bits_per_shot: int
    y: np.ndarray
    layout: Layout


def _load_shard(path: Path, target_key: str) -> _ShardArrays:
    metadata = read_metadata(path)
    if "distance" not in metadata or "rounds" not in metadata:
        raise KeyError(f"{path}: metadata_json must record distance and rounds")
    layout = get_layout(int(metadata["distance"]), int(metadata["rounds"]))

    with np.load(path, allow_pickle=False) as data:
        if "raw_records_packed" in data and "raw_records_shape" in data:
            packed = np.array(data["raw_records_packed"], copy=True)
            shape = tuple(int(x) for x in data["raw_records_shape"])
            if len(shape) != 2:
                raise ValueError(f"{path}: expected raw_records_shape length 2, got {shape}")
            bits_per_shot = shape[1]
            unpacked = None
        elif "raw_records" in data:
            unpacked = np.asarray(data["raw_records"], dtype=np.uint8)
            if unpacked.ndim != 2:
                raise ValueError(f"{path}: expected 2D raw_records, got {unpacked.shape}")
            bits_per_shot = unpacked.shape[1]
            packed = None
        else:
            raise KeyError(
                f"{path}: dataset must contain raw_records or "
                "raw_records_packed/raw_records_shape",
            )

        if bits_per_shot != layout.num_record_bits:
            raise ValueError(
                f"{path}: {bits_per_shot} record bits per shot but offline Bell "
                f"layout for d={layout.distance} r={layout.rounds} expects "
                f"{layout.num_record_bits}",
            )

        if target_key not in data:
            raise KeyError(f"{path} does not contain target key {target_key!r}")
        y = np.asarray(data[target_key], dtype=np.int64)

    return _ShardArrays(
        packed=packed,
        unpacked=unpacked,
        bits_per_shot=bits_per_shot,
        y=y,
        layout=layout,
    )


def _materialize_batch(
    arrays: _ShardArrays,
    indices: np.ndarray,
    path: Path,
    input_repr: str = "bell4",
) -> dict[str, torch.Tensor | str]:
    if arrays.packed is not None:
        flat = np.unpackbits(
            arrays.packed[indices], axis=1, count=arrays.bits_per_shot,
        )
    else:
        assert arrays.unpacked is not None
        flat = arrays.unpacked[indices]

    grid_shape = arrays.layout.grid_shape
    dense = np.zeros((len(indices), int(np.prod(grid_shape))), dtype=np.float32)
    dense[:, arrays.layout.flat_index] = flat
    x = torch.from_numpy(dense.reshape((len(indices),) + grid_shape))

    # Reduce the raw 8-channel (layer, basis, patch) grid to the 4-channel Bell
    # decoder input. The two patches are an entangled logical Bell pair, so the
    # individual per-patch syndromes are 50%-random even at zero noise; only the
    # joint parity s_A xor s_B (measured) and each patch's native-basis readout
    # syndrome are meaningful (all four are 0 with no errors). Channels:
    #   0: S_A^X xor S_B^X  (measured)
    #   1: S_A^Z xor S_B^Z  (measured)
    #   2: S_A^X            (readout, patch-A native X basis)
    #   3: S_B^Z            (readout, patch-B native Z basis)
    b = x.bool()

    def ch(layer: int, basis: int, patch: int) -> torch.Tensor:
        return b[:, channel_index(layer, basis, patch)]

    if input_repr == "bell4":
        # 4 channels on the full (2d+1) grid: measured joint X / joint Z, and the
        # native-basis readouts, each in its own channel.
        x = torch.stack(
            [
                ch(0, 0, 0) ^ ch(0, 0, 1),  # measured X: S_A^X xor S_B^X
                ch(0, 1, 0) ^ ch(0, 1, 1),  # measured Z: S_A^Z xor S_B^Z
                ch(1, 0, 0),                # readout  X: S_A^X
                ch(1, 1, 1),                # readout  Z: S_B^Z
            ],
            dim=1,
        ).to(x.dtype)
    elif input_repr == "even2":
        # 2 channels on the compact (d+1) even-coordinate grid, X and Z checks
        # COMBINED into one graph at their natural positions. X-checks and Z-checks
        # occupy disjoint (y, x) cells (the code's checkerboard), so OR-combining
        # the two bases onto one grid is lossless. Channels are the two record
        # layers only:
        #   0 (measured): S_A^X xor S_B^X at X-cells, S_A^Z xor S_B^Z at Z-cells
        #   1 (readout):  S_A^X          at X-cells, S_B^Z          at Z-cells
        # Every detector sits at even (y, x) (verified in layout), so [::2, ::2]
        # drops only the always-empty data-qubit rows/cols: lossless, and adjacent
        # checks become 1 cell apart so a 3x3 conv sees true neighbours.
        measured = (ch(0, 0, 0) ^ ch(0, 0, 1)) | (ch(0, 1, 0) ^ ch(0, 1, 1))
        readout = ch(1, 0, 0) | ch(1, 1, 1)
        x = (
            torch.stack([measured, readout], dim=1)
            .to(x.dtype)[:, :, ::2, ::2]
            .contiguous()
        )
    elif input_repr == "even1ro":
        # 1 channel on the compact (d+1) even-coordinate grid: the READOUT record
        # layer only (identical to even2 ch1) — S_A^X at X-cells, S_B^Z at
        # Z-cells. The measured layer is dropped entirely; the complement of the
        # online gate's 'even1' (= even2 ch0, measured only).
        readout = ch(1, 0, 0) | ch(1, 1, 1)
        x = (
            readout.unsqueeze(1)
            .to(x.dtype)[:, :, ::2, ::2]
            .contiguous()
        )
    else:
        raise ValueError(
            f"unknown input_repr {input_repr!r} (expected 'bell4', 'even2' or 'even1ro')"
        )
    return {
        "inputs": x,
        "y": torch.from_numpy(arrays.y[indices].copy()),
        "source": str(path),
    }


class BellRecordIterableDataset(IterableDataset):
    """Yields pre-batched dicts of ``(C, W, W)`` grids + four-class labels.

    With ``num_workers > 0`` each worker takes a disjoint slice of the file list
    (stride = num_workers); the file shuffle is worker-independent so the stride
    is a clean partition, while the per-file sample shuffle is worker-dependent.
    """

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        batch_size: int,
        shuffle_files: bool,
        shuffle_samples: bool,
        seed: int,
        target_key: str = "label",
        input_repr: str = "bell4",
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
        self.input_repr = input_repr
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor | str]]:
        info = get_worker_info()
        if info is None:
            worker_id, num_workers = 0, 1
        else:
            worker_id, num_workers = info.id, info.num_workers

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
                yield _materialize_batch(shard, indices, path, self.input_repr)


def build_dataloader(
    paths: Sequence[Path],
    *,
    batch_size: int,
    shuffle_files: bool,
    shuffle_samples: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
    target_key: str = "label",
    prefetch_factor: int | None = 2,
    input_repr: str = "bell4",
) -> DataLoader:
    dataset = BellRecordIterableDataset(
        paths,
        batch_size=batch_size,
        shuffle_files=shuffle_files,
        shuffle_samples=shuffle_samples,
        seed=seed,
        target_key=target_key,
        input_repr=input_repr,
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
# In-memory structured-records dataset (back-compat, small samples / tests)
# ---------------------------------------------------------------------------


class BellOfflineDataset(Dataset):
    """In-memory dataset over the stored ``structured_records`` tensor."""

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        input_key: str = "structured_records",
        target_key: str = "label",
    ) -> None:
        records: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        sample_shape: tuple[int, ...] | None = None
        self.input_key = input_key
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                if input_key not in data:
                    raise KeyError(f"{path}: missing input key {input_key!r}")
                if target_key not in data:
                    raise KeyError(f"{path}: missing target key {target_key!r}")
                x = np.asarray(data[input_key], dtype=np.float32)
                y = np.asarray(data[target_key], dtype=np.int64)
            if x.ndim < 2:
                raise ValueError(f"{path}: expected batched records, got {x.shape}")
            if y.ndim != 1 or y.shape[0] != x.shape[0]:
                raise ValueError(f"{path}: target shape {y.shape} incompatible with {x.shape}")
            if sample_shape is None:
                sample_shape = tuple(x.shape[1:])
            elif tuple(x.shape[1:]) != sample_shape:
                raise ValueError(
                    f"{path}: record shape {tuple(x.shape[1:])} != expected {sample_shape}",
                )
            records.append(x)
            labels.append(y)
        self.records = torch.from_numpy(np.concatenate(records, axis=0))
        self.labels = torch.from_numpy(np.concatenate(labels, axis=0))

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            self.input_key: self.records[index],
            "inputs": self.records[index],
            "label": self.labels[index],
        }
