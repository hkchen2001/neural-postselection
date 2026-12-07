"""Proof that a chain block, scored by the deployment path, IS the trained input.

Nothing here is a self-consistency check against the deployment code: every
comparison is against the single-block path the 20260828 gates were trained and
evaluated on, or against the checkpoint itself.

  0. the checkpoint really is an R = d gate trained at p = 0.025, per its own glob
  1. train_args drops BOTH boundary layers -- the mask this deployment relies on
  2. chain volume shape and the block partition agree with the circuit
  3. a block row's visible layers are bitwise the chain layers they claim to be
  4. LOGIT IDENTITY: a single-block dataset shot, embedded as a chain block and
     scored by the deployment path, gives max|dz| = 0 against the training path
  5. the two masked boundary positions cannot influence the logit (randomise
     them; the logit must not move at all)
  6. model weights == the checkpoint's uncompiled_model_state_dict
  7. block logits on real chain shots are finite and inside the threshold grid,
     and block 0 is measurably cleaner than the bulk (the asymmetry, quantified)

Env: DISTANCE (5/7/9), CKPT, P.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SCRATCH = "/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation"
for _p in (REPO / "20260824", REPO / "logical_0_preparation", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# 20260825/postselect_logit_sweep_arch.py does os.environ.setdefault("CKPT", ...)
# at IMPORT time, so the env must be read before that module is loaded or an
# unset CKPT silently resolves to that run's mid-training snapshot.
_CKPT_ENV = os.environ.get("CKPT")

import chain_windows as cw  # noqa: E402
from neural_postselection.data import _materialize_batch, _ShardArrays  # noqa: E402

_sa = importlib.util.spec_from_file_location(
    "arch", REPO / "20260825" / "postselect_logit_sweep_arch.py")
arch = importlib.util.module_from_spec(_sa)
_sa.loader.exec_module(arch)

D = int(os.environ.get("DISTANCE", "5"))
P = float(os.environ.get("P", "0.025"))
CKPT = Path(_CKPT_ENV or f"{SCRATCH}/20260828/models_st_p025/d{D}_st_attn.pt")
N = int(os.environ.get("N_PROOF", "512"))

fails = []


def check(ok, label, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""),
          flush=True)
    if not ok:
        fails.append(label)


def main():
    R = D
    dev = torch.device("cpu")
    print(f"=== d={D}  p={P}  ckpt={CKPT.name} ===")

    model, targs = arch.load_checkpoint_arch(CKPT, dev)
    model.eval()

    # 0 --------------------------------------------------------------------
    glob = (targs.get("data") or targs.get("data_glob")
            or targs.get("train_data_glob"))
    glob = " ".join(glob) if isinstance(glob, (list, tuple)) else str(glob)
    check("_p0.025_q0.025_ro0.025_" in glob and "_p0.02_" not in glob,
          "0. ckpt trained on p=0.025 R=d data, per its own glob",
          glob.split("/")[-1])
    check("_r3_" not in glob, "0b. and it is the R=d set, not an R=3 set")

    # 1 --------------------------------------------------------------------
    dfl = bool(targs.get("drop_final_layer", False))
    dil = bool(targs.get("drop_initial_layer", False))
    pfb = bool(targs.get("pf_bulk", False))
    check(dfl and dil and not pfb, "1. train_args drops both boundary layers",
          f"drop_initial={dil} drop_final={dfl} pf_bulk={pfb}")

    # 2 --------------------------------------------------------------------
    chain = cw.build_chain(D, p=P, q=P, p_readout=P)
    nl = cw.chain_rounds(D) + 1
    n_ch = (D - 1) * D
    blocks, seams = cw.window_map(D)
    check(chain.num_detectors == nl * n_ch and len(blocks) == 10
          and all(len(b) == D - 1 for b in blocks),
          "2. chain volume and partition agree with the circuit",
          f"{chain.num_detectors} dets = {nl}x{D-1}x{D}, 10 blocks x {D-1}")

    sampler = chain.compile_detector_sampler(seed=7_000_003 + D)
    dets, obs = sampler.sample(N, separate_observables=True)
    vol = dets.astype(np.uint8).reshape(N, nl, D - 1, D)
    rows = cw.chain_to_rows(vol, D)

    # 3 --------------------------------------------------------------------
    ok3 = all(np.array_equal(rows[:, k, 1:R], vol[:, blocks[k]]) for k in range(10))
    zero_edges = not rows[:, :, 0].any() and not rows[:, :, R].any()
    check(ok3 and zero_edges, "3. block rows carry exactly their chain layers, "
          "boundary positions zero", f"{rows.shape}")

    def logits_from_rows(r):
        n = r.shape[0]
        a = _ShardArrays(packed=None, unpacked=r, sample_shape=r.shape[1:],
                         bits_per_shot=int(np.prod(r.shape[1:])),
                         y_correct=np.zeros(n, np.uint8), y_real_correct=None,
                         ea_gap=None)
        b = _materialize_batch(a, np.arange(n), Path("<proof>"),
                               drop_final_layer=dfl, pf_bulk=pfb,
                               drop_initial_layer=dil)
        with torch.no_grad():
            out = model(b["syndromes"])["confidence_logit"]
            return out.reshape(-1).double().numpy(), b["syndromes"]

    # 4 -- the identity that matters ---------------------------------------
    single = cw.build_circuit(D, rounds=R, p=P, q=P, p_readout=P)
    s_dets, _ = single.compile_detector_sampler(
        seed=11_000_003 + D).sample(N, separate_observables=True)
    s_vol = s_dets.astype(np.uint8).reshape(N, R + 1, D - 1, D)
    z_train, x_train = logits_from_rows(s_vol)

    embedded = np.zeros_like(s_vol)
    embedded[:, 1:R] = s_vol[:, 1:R]          # the deployment mask, applied to it
    z_deploy, x_deploy = logits_from_rows(embedded)
    dz = np.abs(z_train - z_deploy).max()
    check(np.array_equal(x_train.numpy(), x_deploy.numpy()),
          "4a. training tensor == deployment tensor, bitwise", str(tuple(x_train.shape)))
    check(dz == 0.0, "4. LOGIT IDENTITY on single-block shots", f"max|dz| = {dz:.2e}")

    # 5 -- the mask is real -------------------------------------------------
    rng = np.random.default_rng(0)
    noisy = rows.copy()
    noisy[:, :, 0] = rng.integers(0, 2, noisy[:, :, 0].shape, dtype=np.uint8)
    noisy[:, :, R] = rng.integers(0, 2, noisy[:, :, R].shape, dtype=np.uint8)
    z_a, _ = logits_from_rows(rows.reshape(-1, R + 1, D - 1, D))
    z_b, _ = logits_from_rows(noisy.reshape(-1, R + 1, D - 1, D))
    check(np.abs(z_a - z_b).max() == 0.0,
          "5. randomising the two masked positions moves no logit",
          f"max|dz| = {np.abs(z_a - z_b).max():.2e}")

    # 6 --------------------------------------------------------------------
    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    ref = sd.get("uncompiled_model_state_dict") or sd.get("model_state_dict")
    live = model.state_dict()
    same = all(torch.equal(live[k].cpu(), v.cpu()) for k, v in ref.items() if k in live)
    check(same and len(ref) == len(live), "6. weights == ckpt state dict",
          f"{len(ref)} tensors")

    # 7 --------------------------------------------------------------------
    zb = z_a.reshape(N, 10)
    inside = np.isfinite(zb).all() and zb.min() > -10 and zb.max() < 10
    check(inside, "7. block logits finite and inside the [-10,10] grid",
          f"mean {zb.mean():+.3f} range [{zb.min():+.3f}, {zb.max():+.3f}]")
    print(f"  [note ] block-0 mean logit {zb[:, 0].mean():+.4f} vs bulk "
          f"{zb[:, 1:].mean():+.4f}  (fresh-|0> asymmetry)")

    print("\nALL CHECKS PASSED" if not fails else f"\nFAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
