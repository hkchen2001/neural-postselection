"""MBQC chain postselection with the 20260922 p-conditioned gates (film / head
fine-tuned from the 20260828 noisy-readout gate on the ro = p label), the gate
bound to the chain's rate.

20260919/MBQC/chain_film.py is reused as a module: it already patches the
20260831 chain driver to rebuild an `arch = st_attn_film` checkpoint and bind it
to P, and adds the `film_*` fields (init ckpt, data_dir, epoch, val loss, bound
p, lam scale) to the tally metadata.  The only thing it gets wrong for these
gates is the free-text `gate` note ("20260916"); this wrapper rewrites it.  The
checkpoint comes from CKPT (the slurm points it at 20260922/models_film).

Block sampler, stitching, calibration, exact tie-break, decoding and tally
schema are the 20260831 / 20260910 program, byte for byte; with SEED=11 the
block stream, seams, readout and tie-break uniforms are those of the 20260910
pf-gate and 20260919 ro0-gate tallies, so every cell is a PAIRED comparison
with both.

    DISTANCE=5 P=0.005 CKPT=$S/20260922/models_film/d5_film.pt TIE_BREAK=1 \\
        ACCS=1.0,0.8,0.6,0.5,0.4,0.2 N_BLOCKS_TOTAL=2e5 OUT=/tmp/x.npz \\
        python 20260922/MBQC/chain_film.py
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
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

_spec = importlib.util.spec_from_file_location(
    "chain_film_20260919", REPO / "20260919" / "MBQC" / "chain_film.py")
cf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cf)        # reads DISTANCE / P / CKPT / OUT / ... from the env, patches its driver copy
pc = cf.pc                          # the patched 20260831 driver
load_bound_film = cf.load_bound_film
P = cf.P

GATE_NOTE = ("p-conditioned gate (20260922: film/head fine-tuned from the 20260828 noisy-readout gate on the "
             "ro = p label, hidden noisy final layer) bound to the chain rate; scored through the 20260831 "
             "chain scorer path (synthetic single-block row -> training loader transform -> model(x, p=P))")

_orig_savez = cf._orig_savez


def savez_ro(path, **kw):
    if "metadata_json" in kw:
        meta = json.loads(kw["metadata_json"])
        meta.update(cf._film_meta)
        meta["gate"] = GATE_NOTE
        meta["label"] = "MWPM correct on the isolated block whose hidden final layer carries data errors at p_readout = p"
        kw["metadata_json"] = json.dumps(meta)
    return _orig_savez(path, **kw)


pc.np.savez_compressed = savez_ro

if __name__ == "__main__":
    pc.main()
