"""Pool the per-task collections of one (d, p) cell into loader-compatible shards.

    python merge_labeled.py --cell-dir $S/20260915/collect/d5_p0.025 \\
        --out-dir $S/20260915/data_mixed --shard-shots 1e6 [--seed 1]

Reads every task_*.npz in --cell-dir, concatenates, shuffles once with a fixed
seed, and writes  <out-dir>/d{d}_p{p}_q{q}_ro{ro}_ID{k}.npz  in the 20260824
shard format (syndromes_packed, syndromes_shape, y_correct, n_shots,
metadata_json) plus per-shot extras the existing loader ignores:

    p, count, bin_id, retain_prob (the task's per-label retention probability
    of that shot -- weight a shot by 1/retain_prob to recover the natural class
    mix at this p), task_seed, batch_id, shot_index.

Also writes <out-dir>/d{d}_p{p}_summary.json with the pooled full-stream
counters (shots seen, correct/wrong seen, kept, LER, per-bin counts).
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cell-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shard-shots", type=float, default=1e6)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    files = sorted(glob.glob(str(a.cell_dir / "task_*.npz")))
    if not files:
        raise SystemExit(f"no task files in {a.cell_dir}")
    parts, seen = [], dict(n_seen=0, n_seen_correct=0, n_seen_wrong=0, n_kept_correct=0, n_kept_wrong=0,
                           bin_n_seen=None, bin_n_wrong=None, tasks=0, tasks_final=0)
    d = p = q = ro = None
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata_json"]))
            d, p, q, ro = int(z["d"]), float(z["p"]), float(z["q"]), float(z["p_readout"])
            y = z["y_correct"]; n = len(y)
            rp = np.where(y == 1, float(z["retain_correct"]), float(z["retain_wrong"])).astype(np.float32)
            parts.append(dict(packed=z["packed"], y=y, count=z["count"], bin_id=z["bin_id"], retain_prob=rp,
                              task_seed=np.full(n, int(z["seed"]), np.int64), batch_id=z["batch_id"],
                              shot_index=z["shot_index"]))
            for k in ("n_seen", "n_seen_correct", "n_seen_wrong", "n_kept_correct", "n_kept_wrong"):
                seen[k] += int(z[k])
            for k in ("bin_n_seen", "bin_n_wrong"):
                seen[k] = z[k].astype(np.int64) if seen[k] is None else seen[k] + z[k]
            seen["tasks"] += 1; seen["tasks_final"] += int(meta.get("final", False))
    cat = {k: np.concatenate([pt[k] for pt in parts]) for k in parts[0]}
    N = len(cat["y"])
    perm = np.random.default_rng(a.seed).permutation(N)
    cat = {k: v[perm] for k, v in cat.items()}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    shape = (d + 1, d - 1, d)
    ss = int(a.shard_shots)
    stem = f"d{d}_p{p:g}_q{q:g}_ro{ro:g}"
    n_shards = 0
    for k, i in enumerate(range(0, N, ss)):
        sl = slice(i, min(i + ss, N))
        n = sl.stop - sl.start
        meta = dict(d=d, p=p, q=q, p_readout=ro, distance=d, rounds=d, shots=n, input_layout="shots,time,rows,cols",
                    input_shape=[n, *shape], n_detectors=int(np.prod(shape)), primary_label="y_correct",
                    source="stratified_data/collect_labeled.py (all wrong up to quota + uniform correct reservoir)",
                    retention="label-only; per-shot retain_prob stored; weight 1/retain_prob restores the natural class mix",
                    cell_dir=str(a.cell_dir), shard=k, generator="20260824/build_circuit.py R=d, stim + pymatching",
                    n_seen_cell=seen["n_seen"], ler_cell=seen["n_seen_wrong"] / max(seen["n_seen"], 1))
        np.savez(a.out_dir / f"{stem}_ID{k+1}.npz", syndromes_packed=cat["packed"][sl],
                 syndromes_shape=np.array([n, *shape]), y_correct=cat["y"][sl], n_shots=np.array(n),
                 p=np.full(n, p, np.float32), count=cat["count"][sl], bin_id=cat["bin_id"][sl],
                 retain_prob=cat["retain_prob"][sl], task_seed=cat["task_seed"][sl], batch_id=cat["batch_id"][sl],
                 shot_index=cat["shot_index"][sl], metadata_json=json.dumps(meta))
        n_shards += 1
    summ = dict(d=d, p=p, q=q, p_readout=ro, shards=n_shards, shard_shots=ss, n_total=N,
                n_correct=int(cat["y"].sum()), n_wrong=int(N - cat["y"].sum()),
                **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in seen.items()},
                ler_cell=seen["n_seen_wrong"] / max(seen["n_seen"], 1),
                retain_correct=seen["n_kept_correct"] / max(seen["n_seen_correct"], 1),
                retain_wrong=seen["n_kept_wrong"] / max(seen["n_seen_wrong"], 1))
    (a.out_dir / f"d{d}_p{p:g}_summary.json").write_text(json.dumps(summ, indent=1))
    print(f"[merge] {a.cell_dir.name}: {seen['tasks']} tasks ({seen['tasks_final']} hit quota), seen {seen['n_seen']:,} "
          f"LER={summ['ler_cell']:.4e}; kept {summ['n_correct']:,} correct + {summ['n_wrong']:,} wrong -> "
          f"{n_shards} shards in {a.out_dir}", flush=True)


if __name__ == "__main__":
    main()
