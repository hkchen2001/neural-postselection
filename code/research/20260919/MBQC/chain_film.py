"""MBQC chain postselection with a p-CONDITIONED gate (20260916 film / head),
the gate bound to the chain's rate.

20260831/MBQC/postselect_chain.py is reused as a module: the only thing it cannot
do is rebuild an `arch = st_attn_film` checkpoint (it goes through 20260825's
`load_checkpoint_arch`).  This wrapper imports the driver, replaces that one
function by `load_film_checkpoint` + `bind_p(gate, P)`, wraps the tally writer to
add the film fields to `metadata_json`, and runs `main()`.  Block sampler,
stitching, calibration, exact tie-break, decoding, tally schema: the 20260831 /
20260910 program, byte for byte.  With SEED=11 the block stream, seams, readout
and tie-break uniforms are the ones 20260910 drew, so the comparison with the pf
gate on the chain is paired.

The chain circuit has p = q = p_readout = P; the gate sees the same visible
volume as in the isolated block and is bound to P (the data rate), which is one
of its training rates.

    DISTANCE=5 P=0.005 CKPT=$S/20260916/models_film/d5_film.pt TIE_BREAK=1 \\
        ACCS=1.0,0.8,0.6,0.5,0.4,0.2 N_BLOCKS_TOTAL=2e5 OUT=/tmp/x.npz \\
        python 20260919/MBQC/chain_film.py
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
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for _p in (REPO / "mixing-p-training", REPO / "20260824"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from model_film import bind_p, load_film_checkpoint  # noqa: E402

if "P" not in os.environ:
    sys.stderr.write("ERROR: set P (the chain rate; the gate is bound to it)\n")
    sys.exit(1)
P = float(os.environ["P"])
if os.environ.get("SCORER", "nn") != "nn":
    sys.stderr.write("ERROR: chain_film.py is for SCORER=nn; the count oracle needs no gate\n")
    sys.exit(1)

_spec = importlib.util.spec_from_file_location(
    "postselect_chain_20260831", REPO / "20260831" / "MBQC" / "postselect_chain.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)            # reads DISTANCE / P / CKPT / OUT / ... from the env
assert pc.P == P, (pc.P, P)

_film_meta: dict = {}


def load_bound_film(path: Path, device: torch.device):
    """Drop-in for arch.load_checkpoint_arch: (model(x) -> logits, train_args)."""
    gate, ck = load_film_checkpoint(path, device)
    cfg = dict(ck["model_config"])
    if cfg.get("arch") != "st_attn_film":
        raise SystemExit(f"{path} is not a FiLM checkpoint (arch={cfg.get('arch')}); "
                         "use 20260910/MBQC/postselect_chain_exact.slurm for plain st_attn gates")
    p_train = tuple(float(v) for v in cfg["p_train"])
    if not (min(p_train) <= P <= max(p_train)):
        raise SystemExit(f"P={P} is outside the gate's training range {p_train}")
    in_grid = any(abs(P - q) < 1e-12 for q in p_train)
    p_ref = float(cfg["p_ref"])
    lam_scale = math.log((1 - P) / P) / math.log((1 - p_ref) / p_ref)
    bound = bind_p(gate, P).to(device).eval()
    ta = dict(ck.get("train_args", {}))
    _film_meta.update({
        "film_cond": cfg["cond"], "film_p_train": list(p_train), "film_p_ref": p_ref,
        "film_bound_p": P, "film_p_in_train_grid": bool(in_grid), "film_lam_scale": lam_scale,
        "film_init_ckpt": str(ta.get("init_ckpt")), "film_epoch": int(ck.get("epoch", -1)),
        "film_best_val_loss": float(ck.get("best_loss", float("nan"))),
        "film_train_data_dir": str(ta.get("data_dir")),
    })
    n_params = sum(q.numel() for q in gate.parameters())
    print(f"  model: arch=st_attn_film cond={cfg['cond']} params={n_params:,} epoch={_film_meta['film_epoch']} "
          f"best_val_loss={_film_meta['film_best_val_loss']:.6g}", flush=True)
    print(f"  bound to p={P} (p_ref={p_ref}, lam scale {lam_scale:.4f}, "
          f"{'a training rate' if in_grid else 'OFF the training grid, inside its range'})", flush=True)
    return bound, ta


_orig_savez = pc.np.savez_compressed


def savez_film(path, **kw):
    if "metadata_json" in kw:
        meta = json.loads(kw["metadata_json"])
        meta.update(_film_meta)
        meta["gate"] = ("p-conditioned gate (20260916) bound to the chain rate; scored through "
                        "the 20260831 chain scorer path (synthetic single-block row -> training "
                        "loader transform -> model(x, p=P))")
        kw["metadata_json"] = json.dumps(meta)
    return _orig_savez(path, **kw)


pc.arch.load_checkpoint_arch = load_bound_film
pc.np.savez_compressed = savez_film

if __name__ == "__main__":
    pc.main()
