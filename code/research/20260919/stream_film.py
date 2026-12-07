"""Streamed postselection sweep for a p-CONDITIONED gate (20260916 FiLM / head
checkpoints), at the rate the shots are drawn at.

20260828/postselect_stream_lowp.py is reused as a module, not copied: the only
thing it cannot do is rebuild an `arch = st_attn_film` checkpoint, because it
goes through 20260825's `load_checkpoint_arch`.  This wrapper imports the
evaluator, replaces that one function by `load_film_checkpoint` + `bind_p(gate, P)`,
and runs its `main()`.  Sampler, decoder, input transform, tally arithmetic and
output schema are therefore the 20260828 ones, byte for byte.

The gate is bound to P = the eval rate (env P): a p-conditioned gate scored at
another p is a different ranker.  P must lie inside the training range; the
tally records whether it is one of the training rates (p_in_train_grid).

Env (on top of the evaluator's): CKPT (a 20260916 checkpoint), P, TAG, OUT_DIR,
SHOTS, SEED, BATCH_SIZE, P_READOUT (default P in the evaluator -- the slurm sets 0).

    DISTANCE=5 P=0.005 P_READOUT=0.0 CKPT=$S/20260916/models_film/d5_film.pt TAG=film \\
        SHOTS=2e5 OUT_DIR=/tmp/x python 20260919/stream_film.py
"""
from __future__ import annotations

# Handle help before imports or environment-driven simulation setup.
if __name__ == "__main__":
    import sys as _cli_sys
    if any(arg in ("-h", "--help") for arg in _cli_sys.argv[1:]):
        print(__doc__ or "Environment-configured research utility.")
        print("\nConfiguration uses environment variables. See docs/REPRODUCING.md; set input and output paths explicitly.")
        raise SystemExit(0)


import importlib.util
import math
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for _p in (REPO / "mixing-p-training", REPO / "20260824"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from model_film import bind_p, load_film_checkpoint  # noqa: E402

if "P" not in os.environ:
    sys.stderr.write("ERROR: set P (the eval rate; the gate is bound to it)\n")
    sys.exit(1)
P = float(os.environ["P"])

_spec = importlib.util.spec_from_file_location(
    "stream_lowp_20260828", REPO / "20260828" / "postselect_stream_lowp.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)          # reads DISTANCE / P / CKPT / TAG / ... from the env
assert ev.P == P, (ev.P, P)

_film_meta: dict = {}


def load_bound_film(path: Path, device: torch.device):
    """Drop-in for arch.load_checkpoint_arch: (model(x) -> logits, train_args)."""
    gate, ck = load_film_checkpoint(path, device)
    cfg = dict(ck["model_config"])
    if cfg.get("arch") != "st_attn_film":
        raise SystemExit(f"{path} is not a FiLM checkpoint (arch={cfg.get('arch')}); "
                         "use 20260907/postselect_stream_pf.slurm for plain st_attn gates")
    p_train = tuple(float(v) for v in cfg["p_train"])
    if not (min(p_train) <= P <= max(p_train)):
        raise SystemExit(f"P={P} is outside the gate's training range {p_train}")
    in_grid = any(abs(P - q) < 1e-12 for q in p_train)
    p_ref = float(cfg["p_ref"])
    lam_scale = math.log((1 - P) / P) / math.log((1 - p_ref) / p_ref)
    bound = bind_p(gate, P).to(device).eval()

    ta = dict(ck.get("train_args", {}))
    d = int(ta.get("d", 0))
    ta["p"] = ",".join(f"{q:g}" for q in p_train)                 # what the evaluator prints as train_p
    ta["data"] = [f"{ta.get('data_dir', '?')}/d{d}_p*_q*_ro0_ID*.npz"]  # and as train_data_glob
    _film_meta.update({
        "film_cond": cfg["cond"], "film_p_train": list(p_train), "film_p_ref": p_ref,
        "film_bound_p": P, "film_p_in_train_grid": bool(in_grid), "film_lam_scale": lam_scale,
        "film_init_ckpt": str(ta.get("init_ckpt")), "film_epoch": int(ck.get("epoch", -1)),
        "film_best_val_loss": float(ck.get("best_loss", float("nan"))),
        "film_d_cond": int(cfg.get("d_cond", -1)),
    })
    n_params = sum(q.numel() for q in gate.parameters())
    print(f"  model: arch=st_attn_film cond={cfg['cond']} params={n_params:,} epoch={_film_meta['film_epoch']} "
          f"best_val_loss={_film_meta['film_best_val_loss']:.6g}", flush=True)
    print(f"  bound to p={P} (p_ref={p_ref}, lam scale {lam_scale:.4f}, "
          f"{'a training rate' if in_grid else 'OFF the training grid, inside its range'}; "
          f"train grid {ta['p']})", flush=True)
    return bound, ta


_orig_write_summary = ev.sweep.write_summary


def write_summary_film(path, **kw):
    meta = dict(kw.get("extra_meta") or {})
    meta.update(_film_meta)
    meta["format_note"] = (
        f"STREAMED sweep of a p-CONDITIONED gate (20260916, cond={_film_meta.get('film_cond')}) "
        f"bound to p={P}, on the R=d + perfect-readout circuit at p=q={P}, p_readout="
        f"{ev.P_READOUT}. Shots sampled from 20260824/build_circuit.py, labelled by "
        "pymatching on the circuit's DEM, transformed by the training loader's own "
        "_materialize_batch (drop_initial + drop_final), scored by model(x, p) with p the "
        "eval rate, and discarded. Every eval rate in {0.025,0.02,0.01,0.005} is one of the "
        "gate's five training rates. Seed convention seed*1000003+d (SEED=k reproduces "
        "collection task k of 20260915 bitwise; eval seeds start at 1001, collection tasks at "
        "7001). Tallies at one rate pool by summation (20260704 schema)."
    )
    kw["extra_meta"] = meta
    return _orig_write_summary(path, **kw)


ev.arch.load_checkpoint_arch = load_bound_film
ev.sweep.write_summary = write_summary_film

if __name__ == "__main__":
    ev.main()
