"""Per-shot logit dump: plain-BCE vs balanced (alpha=0.5) gate on the SAME val shots.

20260715 counterpart of 20260710/analysis/dump_logits_plain_vs_balanced.py,
retargeted at the 20260713_online stage-B data (p_bell=0.1, q=0.01) and the
20260715 checkpoints. Streams the FIRST N_FILES of train.py's held-out val
split (= last ceil(10%) of the sorted glob; its first file is the same
500k-shot file behind analysis/d{d}_logits.npz), runs BOTH gates on each
shot, and stores per-shot arrays:

  plain_logit    float32  log-odds from d{d}_bell_online.pt
  bal_logit      float32  log-odds from d{d}_bell_online_bal05.pt
  agree          bool     offline_agree (1 = 20260712 even1ro decoder correct)
  syndrome_count int16    fired detectors in the measured even grid

Env: DISTANCE (required), N_FILES (default 1), PLAIN_CKPT, BAL_CKPT,
DATA_DIR, OUTPUT, BATCH_SIZE.
"""
from __future__ import annotations

# Handle help before imports or environment-driven simulation setup.
if __name__ == "__main__":
    import sys as _cli_sys
    if any(arg in ("-h", "--help") for arg in _cli_sys.argv[1:]):
        print(__doc__ or "Environment-configured research utility.")
        print("\nConfiguration uses environment variables. See docs/REPRODUCING.md; set input and output paths explicitly.")
        raise SystemExit(0)


import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO / "logical_bell_stim"))

from online.data import build_online_dataloader  # noqa: E402
from online.model import OnlineModelConfig, build_model  # noqa: E402


def env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def load_model(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = OnlineModelConfig(**ckpt["model_config"])
    model = build_model(config).to(device)
    sd = ckpt.get("uncompiled_model_state_dict", ckpt["model_state_dict"])
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.eval()
    return model, ckpt


@torch.no_grad()
def main() -> None:
    distance = int(env_str("DISTANCE", "0"))
    if distance <= 0:
        sys.stderr.write("ERROR: set DISTANCE env var\n")
        sys.exit(1)

    bell_base = env_str("BELL_BASE", "/scratch/gpfs/SARANGG/hc3285/logical_bell_stim")
    data_dir = env_str("DATA_DIR", f"{bell_base}/20260713_online/online_data")
    data_glob = f"{data_dir}/d{distance}/frameI/bell_online_d{distance}_*.npz"
    plain_ckpt = Path(env_str(
        "PLAIN_CKPT", f"{bell_base}/20260715/online_models/d{distance}_bell_online.pt"))
    bal_ckpt = Path(env_str(
        "BAL_CKPT", f"{bell_base}/20260715/online_models/d{distance}_bell_online_bal05.pt"))
    n_files = int(env_str("N_FILES", "1"))
    batch_size = int(env_str("BATCH_SIZE", "8192"))
    output = Path(env_str(
        "OUTPUT", f"{bell_base}/20260715/analysis/d{distance}_logits_plain_vs_bal05.npz"))

    all_files = sorted(glob.glob(data_glob))
    if not all_files:
        raise FileNotFoundError(data_glob)
    n_val = max(1, int(math.ceil(len(all_files) * 0.1)))
    files = all_files[-n_val:][:n_files]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"dump plain-vs-bal05 logits  d={distance}  n_files={len(files)}  device={device}")
    print(f"  plain={plain_ckpt}\n  bal={bal_ckpt}\n  output={output}", flush=True)

    plain_model, plain_meta = load_model(plain_ckpt, device)
    bal_model, bal_meta = load_model(bal_ckpt, device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None

    loader = build_online_dataloader(
        [Path(f) for f in files], batch_size=batch_size, shuffle_files=False,
        shuffle_samples=False, seed=0, num_workers=1,
        pin_memory=device.type == "cuda", target_key="offline_agree",
    )

    plain_logits, bal_logits, agrees, counts = [], [], [], []
    for batch in loader:
        x_cpu = batch["inputs"]
        counts.append(x_cpu.sum(dim=(1, 2, 3)).round().to(torch.int16).numpy())
        agrees.append(batch["y"].numpy().astype(bool))
        x = x_cpu.to(device=device, non_blocking=True)
        x = x.contiguous(memory_format=torch.channels_last)
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                zp = plain_model(x)["confidence_logit"]
                zb = bal_model(x)["confidence_logit"]
        else:
            zp = plain_model(x)["confidence_logit"]
            zb = bal_model(x)["confidence_logit"]
        plain_logits.append(zp.float().cpu().numpy().astype(np.float32))
        bal_logits.append(zb.float().cpu().numpy().astype(np.float32))

    plain_logit = np.concatenate(plain_logits)
    bal_logit = np.concatenate(bal_logits)
    agree = np.concatenate(agrees)
    syndrome_count = np.concatenate(counts)

    metadata = {
        "distance": distance,
        "n_shots": int(len(agree)),
        "files": [os.path.basename(f) for f in files],
        "plain_ckpt": str(plain_ckpt),
        "plain_epoch": int(plain_meta.get("epoch", -1)),
        "bal_ckpt": str(bal_ckpt),
        "bal_epoch": int(bal_meta.get("epoch", -1)),
        "agree_rate": float(agree.mean()),
        "note": "same shots through both gates; first file(s) of the 10% "
                "file-level val split of the 20260713_online glob",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, plain_logit=plain_logit, bal_logit=bal_logit, agree=agree,
        syndrome_count=syndrome_count, metadata_json=np.array(json.dumps(metadata)),
    )
    print(f"saved {output}  n={len(agree)}  agree_rate={agree.mean():.6f}", flush=True)
    print(f"  corr(plain,bal)={np.corrcoef(plain_logit, bal_logit)[0, 1]:.4f}", flush=True)


if __name__ == "__main__":
    main()
