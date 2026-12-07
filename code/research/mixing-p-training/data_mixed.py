"""Cell-uniform loader over the 20260915 mixed-p shards.

Data: `<data_dir>/d{d}_p{p}_q{p}_ro0_ID{k}.npz`, one cell per p, 11 shards of
1e6 shots per cell, 1e7 correct + 1e6 wrong per cell (stratified_data/
merge_labeled.py).  Extras per shot: `p`, `retain_prob`, `count`, `bin_id`.

Every batch holds `batch_per_cell` shots from EVERY cell of the distance, so
each rate gets the same gradient share whatever its natural LER.  The input
transform is neural_postselection.data._materialize_batch with
drop_initial_layer + drop_final_layer, i.e. bitwise the gate's training
loader (smoke_film.py checks this against the standard loader).

Class weights.  Retention in the collection depended on the label only, so
within a cell the kept set is the natural set with its class prior changed
from (1-LER, LER) to (10/11, 1/11).  Balanced BCE is invariant to the class
prior, so the population objective

    L = mean_i  w_{y_i} bce(z_i, y_i),   w_1 = N / (2 n_correct),  w_0 = N / (2 n_wrong)

with the KEPT counts of the cell equals balanced BCE on the natural stream at
that p, and its per-input optimum is the class-conditional log-likelihood
ratio  log P(v | correct, p) / P(v | wrong, p): no p-dependent prior offset.
`retain_prob` is therefore not needed for the objective and is not used.

Validation: the last `n_val_shards` shards (highest ID) of every cell.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
NP_DIR = REPO / "logical_0_preparation" / "neural_postselection"
if str(NP_DIR) not in sys.path:
    sys.path.insert(0, str(NP_DIR))
from data import _ShardArrays, _materialize_batch  # noqa: E402

SHARD_RE = re.compile(r"d(?P<d>\d+)_p(?P<p>[0-9.]+)_q(?P<q>[0-9.]+)_ro(?P<ro>[0-9.]+)_ID(?P<k>\d+)\.npz$")


def shard_info(path: Path) -> dict:
    m = SHARD_RE.search(path.name)
    if not m:
        raise ValueError(f"not a mixed-p shard name: {path.name}")
    return dict(d=int(m["d"]), p=float(m["p"]), q=float(m["q"]), ro=float(m["ro"]), k=int(m["k"]))


def discover_cells(data_dir: Path, d: int, p_values: Sequence[float] | None = None) -> dict[float, list[Path]]:
    """{p: [shard paths sorted by ID]} for one distance; every requested p must be present."""
    cells: dict[float, list[Path]] = {}
    for f in sorted(Path(data_dir).glob(f"d{d}_p*_ID*.npz")):
        info = shard_info(f)
        if info["d"] != d:
            continue
        cells.setdefault(info["p"], []).append(f)
    for p in cells:
        cells[p].sort(key=lambda f: shard_info(f)["k"])
    if p_values is not None:
        missing = [p for p in p_values if float(p) not in cells]
        if missing:
            raise FileNotFoundError(f"no shards for d={d} at p={missing} under {data_dir}")
        cells = {float(p): cells[float(p)] for p in p_values}
    if not cells:
        raise FileNotFoundError(f"no mixed-p shards for d={d} under {data_dir}")
    return dict(sorted(cells.items(), reverse=True))


def shard_shots(path: Path) -> int:
    with np.load(path, allow_pickle=False) as z:
        return int(z["n_shots"]) if "n_shots" in z else int(z["syndromes_shape"][0])


def drop_remainder_shards(cells: dict[float, list[Path]], min_frac: float = 0.5) -> dict[float, list[Path]]:
    """Drop shards holding < min_frac of the cell's largest shard (the merge's last
    shard carries the quota remainder, e.g. 16 shots when a 24-task cell kept 1e7+8)."""
    out = {}
    for p, paths in cells.items():
        n = {f: shard_shots(f) for f in paths}
        top = max(n.values())
        keep = [f for f in paths if n[f] >= min_frac * top]
        for f in paths:
            if f not in keep:
                print(f"[data_mixed] p={p:g}: ignoring remainder shard {f.name} ({n[f]} shots)", flush=True)
        out[p] = keep
    return out


def split_cells(cells: dict[float, list[Path]], n_val_shards: int) -> tuple[dict, dict]:
    train, val = {}, {}
    cells = drop_remainder_shards(cells)
    for p, paths in cells.items():
        if n_val_shards <= 0:
            train[p], val[p] = list(paths), []
            continue
        if len(paths) <= n_val_shards:
            raise ValueError(f"cell p={p} has {len(paths)} shards, cannot hold out {n_val_shards}")
        train[p], val[p] = paths[:-n_val_shards], paths[-n_val_shards:]
    return train, val


def label_counts(paths: Sequence[Path]) -> tuple[int, int]:
    """(n_correct, n_wrong) over the shards; reads the label member only."""
    n1 = n = 0
    for f in paths:
        with np.load(f, allow_pickle=False) as z:
            y = z["y_correct"]
            n1 += int(y.sum()); n += int(len(y))
    return n1, n - n1


def class_weights(train: dict[float, list[Path]]) -> dict[float, tuple[float, float]]:
    """{p: (w_correct, w_wrong)} with w_1 = N/(2 n_1), w_0 = N/(2 n_0) from the kept counts."""
    out = {}
    for p, paths in train.items():
        n1, n0 = label_counts(paths)
        N = n1 + n0
        out[p] = (N / (2.0 * max(n1, 1)), N / (2.0 * max(n0, 1)))
    return out


def read_summary(data_dir: Path, d: int, p: float) -> dict | None:
    f = Path(data_dir) / f"d{d}_p{p:g}_summary.json"
    return json.loads(f.read_text()) if f.exists() else None


# ----------------------------------------------------------------------------
class _Shard:
    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as z:
            packed = np.array(z["syndromes_packed"], copy=True)
            shape = tuple(int(x) for x in z["syndromes_shape"])
            y = np.asarray(z["y_correct"], dtype=np.float32)
            self.p = np.asarray(z["p"], dtype=np.float32) if "p" in z else None
        self.path = path
        self.arrays = _ShardArrays(packed=packed, unpacked=None, sample_shape=shape[1:],
                                   bits_per_shot=int(np.prod(shape[1:])), y_correct=y,
                                   y_real_correct=None, ea_gap=None)
        self.n = len(y)
        if self.p is None:
            self.p = np.full(self.n, shard_info(path)["p"], np.float32)

    def batch(self, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = _materialize_batch(self.arrays, idx, self.path, drop_final_layer=True,
                                 pf_bulk=False, drop_initial_layer=True)
        return out["syndromes"], out["y_correct"], torch.from_numpy(self.p[idx].copy())


class MixedCellDataset(IterableDataset):
    """Yields dicts {syndromes (B,1,T,H,W), y_correct (B,), p (B,), cell (B,)} with
    B = batch_per_cell * n_cells, the first batch_per_cell shots from cell 0, etc.

    One pass = until the first cell runs dry (cells are equal-sized, so ~one pass
    over every shard).  With num_workers > 1 each worker takes every
    num_workers-th shard of each cell (same file permutation in every worker)."""

    def __init__(self, cells: dict[float, list[Path]], *, batch_per_cell: int, shuffle: bool,
                 seed: int) -> None:
        super().__init__()
        if batch_per_cell <= 0:
            raise ValueError("batch_per_cell must be positive")
        self.p_values = list(cells.keys())
        self.cells = [list(cells[p]) for p in self.p_values]
        self.batch_per_cell = int(batch_per_cell)
        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0

    @property
    def batch_size(self) -> int:
        return self.batch_per_cell * len(self.cells)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _cell_iter(self, paths: list[Path], worker_id: int, num_workers: int,
                   file_rng: np.random.Generator, rng: np.random.Generator) -> Iterator:
        order = np.arange(len(paths))
        if self.shuffle:
            file_rng.shuffle(order)
        for fi in order[worker_id::num_workers]:
            shard = _Shard(paths[int(fi)])
            sample_order = np.arange(shard.n)
            if self.shuffle:
                rng.shuffle(sample_order)
            for start in range(0, shard.n - self.batch_per_cell + 1, self.batch_per_cell):
                yield shard.batch(sample_order[start:start + self.batch_per_cell])

    def __iter__(self) -> Iterator[dict]:
        info = get_worker_info()
        worker_id, num_workers = (0, 1) if info is None else (info.id, info.num_workers)
        base = (self.seed * 1_000_003 + self._epoch * 7919) & 0xFFFFFFFF
        iters = []
        for ci, paths in enumerate(self.cells):
            file_rng = np.random.default_rng(base + 101 * ci)
            rng = np.random.default_rng((base + 101 * ci + (worker_id + 1) * 2_654_435_761) & 0xFFFFFFFF)
            iters.append(self._cell_iter(paths, worker_id, num_workers, file_rng, rng))
        while True:
            parts = []
            for ci, it in enumerate(iters):
                try:
                    parts.append((ci, next(it)))
                except StopIteration:
                    return
            x = torch.cat([b[0] for _, b in parts])
            y = torch.cat([b[1] for _, b in parts])
            p = torch.cat([b[2] for _, b in parts])
            cell = torch.cat([torch.full((len(b[1]),), ci, dtype=torch.int64) for ci, b in parts])
            yield {"syndromes": x, "y_correct": y, "p": p, "cell": cell}


def build_mixed_loader(cells: dict[float, list[Path]], *, batch_per_cell: int, shuffle: bool, seed: int,
                       num_workers: int, pin_memory: bool, prefetch_factor: int = 2) -> DataLoader:
    ds = MixedCellDataset(cells, batch_per_cell=batch_per_cell, shuffle=shuffle, seed=seed)
    kwargs: dict = dict(batch_size=None, num_workers=num_workers, pin_memory=pin_memory)
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = prefetch_factor or 2
    return DataLoader(ds, **kwargs)
