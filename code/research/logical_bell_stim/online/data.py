"""Dataset helpers for ONLINE logical-Bell ``bell_online_*.npz`` files.

The online confidence estimator sees only the **layer-0 measured syndrome** in
the same dense compact even-grid format the offline ``even2`` classifier uses
(X and Z checks combined at their natural positions on the ``(d+1) x (d+1)``
even-coordinate grid), and is trained against ``offline_agree`` -- the bit
"did the offline classifier decode this shot correctly" written by
``generate_online_data.py``.

Rather than re-deriving the grid reduction, this module wraps the offline
streaming dataset with ``input_repr='even2'`` and keeps **channel 0 only**
(the measured layer); channel 1 (readout) is exactly the information the
online net must not see. This guarantees the input format is bit-identical
to the offline classifier's measured channel:

    inputs  float32 (batch, 1, d+1, d+1)   'even1' = even2 channel 0
    y       int64   (batch,)               offline_agree in {0, 1}

The online files store the same bit-packed ``raw_records_packed`` as the
offline files, so the offline loader machinery (layout scatter, worker
sharding, epoch chunking) applies unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, get_worker_info

# Reuse the offline package's loader machinery (layout scatter + even2 reduction).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline.data import (  # noqa: E402
    BellRecordIterableDataset,
    _load_shard,
    _materialize_batch,
    default_num_workers,
    expand_paths,
    read_metadata,
)

__all__ = [
    "BellOnlineIterableDataset",
    "BellOnlineMixedIterableDataset",
    "build_online_dataloader",
    "default_num_workers",
    "expand_paths",
    "read_metadata",
]


class BellOnlineIterableDataset(BellRecordIterableDataset):
    """Streaming online dataset: measured-layer-only input + offline_agree target.

    Identical file/worker/shuffle behaviour to the offline dataset; the only
    change is the per-batch transform -- keep the measured channel (even2 ch0)
    and read the target from ``offline_agree`` (bool -> int64 {0,1}).
    """

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        batch_size: int,
        shuffle_files: bool,
        shuffle_samples: bool,
        seed: int,
        target_key: str = "offline_agree",
    ) -> None:
        super().__init__(
            paths,
            batch_size=batch_size,
            shuffle_files=shuffle_files,
            shuffle_samples=shuffle_samples,
            seed=seed,
            target_key=target_key,
            input_repr="even2",  # then slice ch0 (measured) below
        )

    def __iter__(self) -> Iterator[dict[str, torch.Tensor | str]]:
        for batch in super().__iter__():
            # even2 channels: 0 = measured, 1 = readout. The online net sees
            # only the measured layer.
            batch["inputs"] = batch["inputs"][:, :1].contiguous()
            yield batch


class BellOnlineMixedIterableDataset(BellOnlineIterableDataset):
    """Online dataset with a fixed per-batch quota of disagree-pool rows.

    Explicit-mixing rebalancing (the data-route alternative to
    ``--balanced-bce``): every yielded batch of size B holds exactly
    ``round(mix_frac * B)`` rows drawn (with replacement) from a small
    all-wrong pool (e.g. the 20260711 disagree files) and ``B - k`` rows from
    the natural parent stream, so the wrong class appears in every batch at a
    controlled rate instead of its ~1e-3..1e-4 natural density.

    The pool is materialized once per worker into the same even1 input format
    the parent stream yields (even2 layout scatter, then channel 0), so mixed
    rows are bit-identical in format. Pool draws are seeded per
    (seed, epoch, worker), giving reproducible but epoch-varying mixtures.
    Parent rows beyond ``B - k`` in each incoming batch are dropped, keeping
    the yielded batch size (and memory footprint) unchanged.
    """

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        mix_paths: Sequence[Path],
        mix_frac: float,
        batch_size: int,
        shuffle_files: bool,
        shuffle_samples: bool,
        seed: int,
        target_key: str = "offline_agree",
    ) -> None:
        if not 0.0 < mix_frac < 1.0:
            raise ValueError(f"mix_frac must be in (0, 1), got {mix_frac}")
        if not mix_paths:
            raise ValueError("mix_paths is empty")
        super().__init__(
            paths,
            batch_size=batch_size,
            shuffle_files=shuffle_files,
            shuffle_samples=shuffle_samples,
            seed=seed,
            target_key=target_key,
        )
        self.mix_paths = [Path(p) for p in mix_paths]
        self.mix_frac = float(mix_frac)
        self._pool_inputs: torch.Tensor | None = None
        self._pool_y: torch.Tensor | None = None

    def _materialize_pool(self) -> None:
        if self._pool_inputs is not None:
            return
        chunks = []
        ys = []
        for path in self.mix_paths:
            shard = _load_shard(path, self.target_key)
            n = len(shard.y)
            for start in range(0, n, 65536):
                idx = np.arange(start, min(start + 65536, n))
                batch = _materialize_batch(shard, idx, path, "even2")
                chunks.append(batch["inputs"][:, :1].contiguous())
                ys.append(batch["y"])
        self._pool_inputs = torch.cat(chunks)
        self._pool_y = torch.cat(ys)
        n_wrong = int((self._pool_y == 0).sum())
        if n_wrong != len(self._pool_y):
            raise ValueError(
                f"mix pool is not all-wrong: {len(self._pool_y) - n_wrong} of "
                f"{len(self._pool_y)} rows have {self.target_key}=1"
            )

    def __iter__(self) -> Iterator[dict[str, torch.Tensor | str]]:
        self._materialize_pool()
        pool_x = self._pool_inputs
        pool_y = self._pool_y
        assert pool_x is not None and pool_y is not None
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        epoch = self._epoch
        gen = torch.Generator().manual_seed(
            (self.seed * 1_000_003 + epoch * 1_009 + worker_id) % (2**63 - 1)
        )
        for batch in super().__iter__():
            x = batch["inputs"]
            y = batch["y"]
            b = int(y.shape[0])
            k = min(int(round(self.mix_frac * b)), b)
            if k == 0:
                yield batch
                continue
            pick = torch.randint(0, len(pool_y), (k,), generator=gen)
            x = torch.cat([x[: b - k], pool_x[pick]])
            y = torch.cat([y[: b - k], pool_y[pick]])
            perm = torch.randperm(b, generator=gen)
            batch["inputs"] = x[perm].contiguous()
            batch["y"] = y[perm].contiguous()
            yield batch


def build_online_dataloader(
    paths: Sequence[Path],
    *,
    batch_size: int,
    shuffle_files: bool,
    shuffle_samples: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
    target_key: str = "offline_agree",
    prefetch_factor: int | None = 2,
    mix_paths: Sequence[Path] | None = None,
    mix_frac: float = 0.0,
) -> DataLoader:
    if mix_paths:
        dataset: BellOnlineIterableDataset = BellOnlineMixedIterableDataset(
            paths,
            mix_paths=mix_paths,
            mix_frac=mix_frac,
            batch_size=batch_size,
            shuffle_files=shuffle_files,
            shuffle_samples=shuffle_samples,
            seed=seed,
            target_key=target_key,
        )
    else:
        dataset = BellOnlineIterableDataset(
            paths,
            batch_size=batch_size,
            shuffle_files=shuffle_files,
            shuffle_samples=shuffle_samples,
            seed=seed,
            target_key=target_key,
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
