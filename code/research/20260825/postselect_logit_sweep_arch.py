"""Log-odds postselection sweep for the 20260824 architecture family (A/B/C).

The sweep itself is the 20260806 driver, **imported and run unchanged** --
same threshold grid, same tally arithmetic, same 20260704 output schema, same
periodic-save/resume behaviour, and the same rule that the checkpoint's own
``drop_final_layer`` / ``drop_initial_layer`` / ``pf_bulk`` train_args are what
the eval loader applies.

Two things are patched, both because the 20260806 driver predates these models:

1. ``load_checkpoint`` -- ``neural_postselection/evaluate.py`` can only rebuild a
   ``ModelConfig`` network. The 20260824 checkpoints store a ``model_config``
   for ``model_st.STConfig`` (``st_attn`` / ``st_cnn``) or
   ``model_attn.AttnModelConfig`` (``cnn`` / ``cnn_attn``), so the loader
   dispatches on ``model_config["arch"]`` and rebuilds with that module. The
   weights come from ``uncompiled_model_state_dict``, i.e. the un-``torch.compile``d
   parameters, exactly as training saved them.

2. tally metadata -- the 20260806 ``format_note`` names the 20260521 dataset.
   Rewritten here to the real provenance (20260824 data, arch, parameter count)
   so the npz does not carry a false description. ``extra_meta`` is spread last
   in the driver's metadata dict, so this is an override, not an edit.

Defaults point at the 20260824 p=0.02 noisy-readout data and this run's models_st;
every 20260806 env knob (DISTANCE, CKPT, TAG, DATA_GLOB, OUT_DIR, OUTPUT,
BATCH_SIZE, NUM_WORKERS, LOGIT_MIN/MAX, N_THRESH, VAL_FRACTION, EVAL_FILES,
TIME_LIMIT_SEC) still applies.

The eval split is the driver's default ``EVAL_FILES=val`` = the last
ceil(0.1 * n_files) of the sorted glob. Training reached its val split through
``expand_paths`` -> ``split_train_val``, which is ``sorted(glob)`` then the same
last-10%, so the two are the same ten files by construction; the
``test_input_identity.py`` check in this directory verifies that, and that the
tensors and logits agree bitwise.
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
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent          # 20260825 -- this eval run
REPO = HERE.parent
SRC = REPO / "20260824"                          # model_st.py / model_attn.py, read-only
SCRATCH = "/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation"
RUN_SRC = f"{SCRATCH}/20260824"                  # data + trained checkpoints
RUN = f"{SCRATCH}/20260825"                      # snapshots + tallies written here

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# ---- defaults, applied before the driver reads the environment ----------------
_distance = os.environ.get("DISTANCE", "")
_arch = os.environ.get("ARCH", "st_attn")
_p = os.environ.get("P", "0.02")
_q = os.environ.get("Q", _p)
_ro = os.environ.get("P_READOUT", _p)
if _distance:
    os.environ.setdefault(
        "DATA_GLOB", f"{RUN_SRC}/data/d{_distance}_p{_p}_q{_q}_ro{_ro}_ID*.npz")
    os.environ.setdefault(
        "CKPT", f"{RUN}/ckpt_snapshots/d{_distance}_{_arch}_best.pt")
os.environ.setdefault("OUT_DIR", f"{RUN}/eval")
os.environ.setdefault("TAG", _arch)

# ---- import the 20260806 sweep body ------------------------------------------
_spec = importlib.util.spec_from_file_location(
    "sweep_20260806", REPO / "20260806" / "postselect_logit_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sweep)

_seen: dict = {}


def load_checkpoint_arch(path: Path, device: torch.device):
    """Rebuild a 20260824 model from its own stored model_config."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config = dict(ckpt["model_config"])
    arch = config.get("arch", "cnn")

    if arch in ("st_attn", "st_cnn"):
        from model_st import STConfig, build_model  # noqa: PLC0415
        model = build_model(STConfig(**config)).to(device)
    elif arch in ("cnn", "cnn_attn"):
        from model_attn import AttnModelConfig, build_model  # noqa: PLC0415
        model = build_model(AttnModelConfig(**config)).to(device)
    else:  # the older neural_postselection family
        from model import ModelConfig, build_model  # noqa: PLC0415
        model = build_model(ModelConfig(**config)).to(device)

    state = ckpt.get("uncompiled_model_state_dict", ckpt["model_state_dict"])
    model.load_state_dict(state)
    model.eval()

    _seen["arch"] = arch
    _seen["model_config"] = config
    _seen["params"] = int(sum(p.numel() for p in model.parameters()))
    _seen["epoch"] = int(ckpt.get("epoch", -1))
    _seen["best_loss"] = float(ckpt.get("best_loss", float("nan")))
    print(f"  model: arch={arch} params={_seen['params']:,} "
          f"epoch={_seen['epoch']} best_val_loss={_seen['best_loss']:.6g}", flush=True)
    return model, ckpt.get("train_args", {})


_write_summary = sweep.write_summary


def write_summary_arch(output, *, extra_meta, **kwargs):
    meta = dict(extra_meta)
    meta.update(
        arch=_seen.get("arch"),
        model_config=_seen.get("model_config"),
        params=_seen.get("params"),
        ckpt_best_val_loss=_seen.get("best_loss"),
        data_glob=os.environ.get("DATA_GLOB"),
        format_note=(
            "20260824 logical-|0> noisy-readout dataset (p=q=p_readout as in "
            "data_glob). Log-odds postselection sweep of a 20260824 "
            f"arch={_seen.get('arch')} gate over the held-out last-10% shards, "
            "the same files the training run held out. The ckpt's input variant "
            "(drop_final_layer / drop_initial_layer / pf_bulk) is auto-applied. "
            "Tally only, no shots stored (20260704 schema)."
        ),
    )
    return _write_summary(output, extra_meta=meta, **kwargs)


sweep.load_checkpoint = load_checkpoint_arch
sweep.write_summary = write_summary_arch

if __name__ == "__main__":
    sweep.main()
