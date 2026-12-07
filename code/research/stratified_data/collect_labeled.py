"""Label-stratified streaming collection of R = d blocks at one (d, p): ALL wrong
shots up to a quota, plus a uniform reservoir of correct shots up to a quota.

One process = one array task = one seed.  It streams fresh shots from the
circuit (stim sampler, MWPM labels -- the 20260828 stream recipe), counts every
shot (full-stream counters, and per visible-count bin for the audit), keeps
every WRONG shot until --n-wrong is reached, and keeps a uniform reservoir
(algorithm R) of --n-correct CORRECT shots, so the kept correct shots are a
random sample of all correct shots the task saw.  Retention therefore depends
on the label ONLY; within a label it is uniform, and the per-label retention
probabilities are stored (r_wrong = kept/seen, r_correct = kept/seen) so a
trainer can undo the class re-weighting with 1/r weights if it wants the
natural P(correct | syndrome) back.

Stops at the quotas, at --shots, or at --time-limit; saves every
--save-every seconds (atomic) so a wall kill loses at most that much.  Output
(per task, merged later by merge_labeled.py):

    packed (N, nbytes) uint8 FULL record (all R+1 layers, loader-compatible)
    y_correct, count, bin_id, batch_id, shot_index          per shot
    seed, d, p, q, p_readout, n_seen, n_seen_correct, n_seen_wrong,
    n_kept_correct, n_kept_wrong, retain_correct, retain_wrong,
    bin_n_seen, bin_n_wrong, elapsed_sec, metadata_json

    python collect_labeled.py --d 9 --p 0.005 --n-correct 5e4 --n-wrong 5e3 \\
        --seed 7261 --out $S/20260915/collect/d9_p0.005/task_7261.npz --time-limit 82800
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "20260824"))
from bins import BIN_UPPER, N_BINS, bin_of, full_shape, unpack, visible_count  # noqa: E402


class LabelReservoir:
    """Uniform reservoir of capacity cap (algorithm R) over a label's stream."""

    def __init__(self, cap, nbytes, rng):
        self.cap, self.rng, self.seen, self.fill = int(cap), rng, 0, 0
        self.packed = np.zeros((self.cap, nbytes), np.uint8)
        self.count = np.zeros(self.cap, np.int32)
        self.batch_id = np.zeros(self.cap, np.int64)
        self.shot_index = np.zeros(self.cap, np.int64)

    def add(self, packed, count, batch_id, shot_index):
        n = len(packed)
        if n == 0 or self.cap == 0:
            self.seen += n; return
        k = self.seen + np.arange(1, n + 1)
        slot = np.where(k <= self.cap, k - 1, self.rng.integers(0, k, dtype=np.int64))
        keep = slot < self.cap
        self.seen += n
        if not keep.any():
            return
        slot = slot[keep]; src = np.flatnonzero(keep)
        sel, first_rev = np.unique(slot[::-1], return_index=True)       # last hit per slot wins
        src = src[len(slot) - 1 - first_rev]
        self.packed[sel] = packed[src]; self.count[sel] = count[src]
        self.batch_id[sel] = batch_id; self.shot_index[sel] = shot_index[src]
        self.fill = min(self.cap, self.seen)

    def arrays(self):
        n = self.fill
        return dict(packed=self.packed[:n], count=self.count[:n], batch_id=self.batch_id[:n],
                    shot_index=self.shot_index[:n])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--q", type=float, default=None)
    ap.add_argument("--ro", type=float, default=0.0)
    ap.add_argument("--n-correct", type=float, required=True)
    ap.add_argument("--n-wrong", type=float, required=True)
    ap.add_argument("--shots", type=float, default=1e13, help="hard cap on shots streamed")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--time-limit", type=float, default=None)
    ap.add_argument("--save-every", type=float, default=900.0)
    ap.add_argument("--log-every", type=float, default=300.0)
    a = ap.parse_args()
    q = a.p if a.q is None else a.q
    if a.seed is None:
        a.seed = 7000 + int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    a.out.parent.mkdir(parents=True, exist_ok=True)

    import pymatching, stim  # noqa: E402
    from build_circuit import build_circuit  # noqa: E402
    circuit = build_circuit(a.d, p=a.p, q=q, p_readout=a.ro)
    matcher = pymatching.Matching.from_detector_error_model(circuit.detector_error_model())
    sampler = circuit.compile_detector_sampler(seed=a.seed * 1_000_003 + a.d)
    sh = full_shape(a.d)
    assert int(np.prod(sh)) == circuit.num_detectors
    nbytes = (int(np.prod(sh)) + 7) // 8
    rng = np.random.default_rng(a.seed * 7919 + a.d)
    res_c = LabelReservoir(int(a.n_correct), nbytes, rng)
    res_w = LabelReservoir(int(a.n_wrong), nbytes, rng)
    n_seen = 0
    bin_seen = np.zeros(N_BINS, np.int64); bin_wrong = np.zeros(N_BINS, np.int64)
    t0 = t_save = t_log = time.time()
    batch_id = 0

    def save(final=False):
        C, W = res_c.arrays(), res_w.arrays()
        packed = np.concatenate([C["packed"], W["packed"]])
        y = np.concatenate([np.ones(res_c.fill, np.uint8), np.zeros(res_w.fill, np.uint8)])
        count = np.concatenate([C["count"], W["count"]])
        meta = dict(d=a.d, p=a.p, q=q, p_readout=a.ro, seed=a.seed, batch=a.batch,
                    n_correct_quota=int(a.n_correct), n_wrong_quota=int(a.n_wrong),
                    decoder=f"pymatching {pymatching.__version__} from DEM", sampler=f"stim {stim.__version__}",
                    circuit="20260824/build_circuit.py R=d", visible="drop layer 0 and layer R",
                    bins_upper=list(BIN_UPPER), final=bool(final), elapsed_sec=time.time() - t0,
                    retention="all wrong up to quota; uniform reservoir of correct; label-only dependence")
        tmp = a.out.with_name(a.out.stem + ".tmp.npz")
        np.savez(tmp, packed=packed, y_correct=y, count=count, bin_id=bin_of(count),
                 batch_id=np.concatenate([C["batch_id"], W["batch_id"]]),
                 shot_index=np.concatenate([C["shot_index"], W["shot_index"]]),
                 seed=np.array(a.seed), d=np.array(a.d), p=np.array(a.p), q=np.array(q), p_readout=np.array(a.ro),
                 n_seen=np.array(n_seen), n_seen_correct=np.array(res_c.seen), n_seen_wrong=np.array(res_w.seen),
                 n_kept_correct=np.array(res_c.fill), n_kept_wrong=np.array(res_w.fill),
                 retain_correct=np.array(res_c.fill / max(res_c.seen, 1)),
                 retain_wrong=np.array(res_w.fill / max(res_w.seen, 1)),
                 bin_n_seen=bin_seen, bin_n_wrong=bin_wrong, elapsed_sec=np.array(time.time() - t0),
                 metadata_json=json.dumps(meta))
        os.replace(tmp, a.out)

    print(f"[collect] d={a.d} p={a.p} q={q} ro={a.ro} seed={a.seed} quotas correct={int(a.n_correct):,} "
          f"wrong={int(a.n_wrong):,} batch={a.batch} time_limit={a.time_limit}", flush=True)
    while n_seen < a.shots and res_w.fill < res_w.cap:
        now = time.time()
        if a.time_limit is not None and now - t0 > a.time_limit:
            print("[collect] time limit reached", flush=True); break
        dets, obs = sampler.sample(a.batch, separate_observables=True)
        pred = matcher.decode_batch(dets)[:, 0].astype(np.uint8)
        y = (pred == obs[:, 0].astype(np.uint8))
        packed = np.packbits(dets.astype(np.uint8), axis=1)
        cnt = visible_count(unpack(packed, a.d)); b = bin_of(cnt)
        bin_seen += np.bincount(b, minlength=N_BINS); bin_wrong += np.bincount(b[~y], minlength=N_BINS)
        idx = np.arange(a.batch, dtype=np.int64)
        res_c.add(packed[y], cnt[y], batch_id, idx[y])
        res_w.add(packed[~y], cnt[~y], batch_id, idx[~y])
        n_seen += a.batch; batch_id += 1
        now = time.time()
        if now - t_log >= a.log_every:
            r = n_seen / (now - t0)
            need = (res_w.cap - res_w.fill) / max(res_w.seen / max(n_seen, 1), 1e-12)
            print(f"[collect] seen={n_seen:,} ({r:,.0f}/s) wrong kept={res_w.fill:,}/{res_w.cap:,} "
                  f"correct seen={res_c.seen:,} LER={res_w.seen/max(n_seen,1):.3e} eta={need/max(r,1e-9)/3600:.2f}h", flush=True)
            t_log = now
        if now - t_save >= a.save_every:
            save(); t_save = now
    save(final=res_w.fill >= res_w.cap)
    el = time.time() - t0
    print(f"[collect] done: seen={n_seen:,} in {el:.0f}s ({n_seen/max(el,1e-9):,.0f}/s)  "
          f"kept correct={res_c.fill:,}/{res_c.seen:,} (r={res_c.fill/max(res_c.seen,1):.3e})  "
          f"kept wrong={res_w.fill:,}/{res_w.seen:,} (r={res_w.fill/max(res_w.seen,1):.3f})  "
          f"LER={res_w.seen/max(n_seen,1):.4e}  -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
