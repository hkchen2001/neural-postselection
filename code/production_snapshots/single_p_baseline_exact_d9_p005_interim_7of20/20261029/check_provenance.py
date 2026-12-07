"""Provenance gate for the single-p noisy-readout baseline (20260828 d9 gate).

Asserts, from the checkpoint's OWN train_args, that the gate loaded by the chain
driver is the one the run claims: trained only on the p = q = p_readout = 0.025
R = d logical-|0> set with NOISY readout (ro0.025 in the data glob), target
y_correct, both boundary layers dropped.  Writes a provenance JSON next to the
tallies (checkpoint sha256, code sha256s, library versions, the env the driver
will read) so every shard is traceable without the logs.

Env: DISTANCE, CKPT, PROV_OUT (json path), plus whatever the driver reads.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pymatching
import stim
import torch

REPO = Path(__file__).resolve().parent.parent
SCRATCH = "/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation"
D = int(os.environ["DISTANCE"])
CKPT = Path(os.environ.get("CKPT", f"{SCRATCH}/20260828/models_st_p025/d{D}_st_attn.pt"))
PROV_OUT = os.environ.get("PROV_OUT", "")

EXPECT_CKPT = f"{SCRATCH}/20260828/models_st_p025/d{D}_st_attn.pt"
EXPECT_SHA = {  # measured 2026-10-29 (single_p_noisy_readout_baseline pack)
    5: "4f715fa0023a05a6b1d63cf3b2c4d3743ca50e27055bd0eac9c9d18a1bdfcdaf",
    7: "10774a16121de070d139c7eb31d2099881ec3ce04e48521144751fb9d8cd463c",
    9: "f3c458d5dec88f5a8a6fd87c4fb875ec5cd632c565f1f6630055e251bf2ce14e",
}
CODE = [
    REPO / "20260831/MBQC/postselect_chain.py",
    REPO / "20260831/MBQC/chain_stitch.py",
    REPO / "20260831/MBQC/chain_windows.py",
    REPO / "20260831/MBQC/test_stitch_identity.py",
    REPO / "20260831/MBQC/test_window_identity.py",
    REPO / "20260825/postselect_logit_sweep_arch.py",
    REPO / "20260824/build_circuit.py",
    REPO / "20261029/run_shard.sh",
    REPO / "20261029/check_provenance.py",
]

fails = []


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(ok, label, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""),
          flush=True)
    if not ok:
        fails.append(label)


def main() -> int:
    print(f"=== provenance: d={D} ckpt={CKPT} ===", flush=True)
    check(str(CKPT.resolve()) == EXPECT_CKPT, "P0. checkpoint path is the 20260828 gate",
          str(CKPT))
    sha = sha256(CKPT)
    check(sha == EXPECT_SHA.get(D), "P1. checkpoint sha256 matches the packed baseline",
          sha[:16])
    check("20260903" not in str(CKPT) and "pf" not in CKPT.parent.name,
          "P2. not the perfect-readout (20260903) checkpoint")

    sd = torch.load(CKPT, map_location="cpu", weights_only=False)
    ta = sd["train_args"]
    glob = ta["data"]
    glob = " ".join(glob) if isinstance(glob, (list, tuple)) else str(glob)
    check("/20260824/data/" in glob and f"d{D}_p0.025_q0.025_ro0.025_" in glob,
          "P3. trained ONLY on the p=q=p_readout=0.025 noisy-readout set",
          glob.split("/")[-1])
    check("ro0.0_" not in glob and "_ro0_" not in glob,
          "P4. readout noise in the training data is NOT zero")
    check(ta.get("target_key") == "y_correct", "P5. label = y_correct (MWPM on the noisy "
          "circuit incl. its noisy readout)", str(ta.get("target_key")))
    check(bool(ta.get("drop_final_layer")) and bool(ta.get("drop_initial_layer"))
          and not bool(ta.get("pf_bulk")),
          "P6. input mask: drop_initial + drop_final, no pf_bulk")
    check(ta.get("arch") == "st_attn" and int(sd.get("epoch", -1)) == int(ta.get("epochs", -2)),
          "P7. st_attn, final epoch of its schedule",
          f"arch={ta.get('arch')} epoch={sd.get('epoch')}/{ta.get('epochs')}")

    env = {k: os.environ.get(k) for k in
           ("DISTANCE", "P", "SEED", "CKPT", "OUT", "N_BLOCKS_TOTAL", "BATCH", "N_CAL",
            "CHAIN_BATCH", "MAX_CHAINS", "ACCS", "TIE_BREAK", "TAUS", "SCORER",
            "TIME_LIMIT_SEC", "SAVE_EVERY_SEC", "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID",
            "SLURM_ARRAY_TASK_ID")}
    check(env.get("TIE_BREAK") == "1", "P8. TIE_BREAK=1 (exact acceptance, randomized "
          "tie-break) is set for the driver")
    check(not env.get("TAUS"), "P9. TAUS unset (tie-break would be silently ignored)")
    check(env.get("SCORER", "nn") in (None, "nn"), "P10. SCORER is the NN gate")
    accs = [float(x) for x in (env.get("ACCS") or "").split(",")] if env.get("ACCS") else []
    check(accs == [1.0, 0.8, 0.6, 0.5, 0.4, 0.2], "P11. ACCS = 1.0,0.8,0.6,0.5,0.4,0.2",
          str(accs))
    check(env.get("P") == "0.005" and env.get("DISTANCE") == "9",
          "P12. cell is d=9, p=q=p_readout=0.005", f"d={env.get('DISTANCE')} p={env.get('P')}")

    prov = {
        "checkpoint": str(CKPT), "checkpoint_sha256": sha, "checkpoint_epoch": sd.get("epoch"),
        "checkpoint_best_loss": sd.get("best_loss"),
        "train_args": {k: (v if isinstance(v, (int, float, str, bool, list, type(None)))
                           else str(v)) for k, v in ta.items()},
        "code_sha256": {str(p.relative_to(REPO)): (sha256(p) if p.exists() else None)
                        for p in CODE},
        "versions": {"stim": stim.__version__, "pymatching": pymatching.__version__,
                     "torch": torch.__version__, "numpy": np.__version__,
                     "python": sys.version.split()[0]},
        "driver_env": env,
        "seed_convention": {"block_sampler": "SEED * 1_000_003 + D",
                            "tie_break_rng": "SEED * 7919 + D"},
        "chain": {"rounds": 10 * D, "detector_layers": 10 * D + 1, "blocks": 10,
                  "visible_layers_per_block": D - 1,
                  "hidden_layers": "index 0, nine seams (kR), readout (10R)",
                  "decoder": "pymatching MWPM on the full-chain DEM (sees all layers)"},
    }
    if PROV_OUT:
        Path(PROV_OUT).parent.mkdir(parents=True, exist_ok=True)
        with open(PROV_OUT, "w") as fh:
            json.dump(prov, fh, indent=1, sort_keys=True)
        print(f"  provenance -> {PROV_OUT}", flush=True)
    print("\nPROVENANCE PASSED" if not fails else f"\nPROVENANCE FAILED: {fails}", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
