# Online logical-Bell confidence estimator

Stages 2–3 of the two-stage pipeline (the Bell analogue of
`logical_0_stim/online/`). The **online net never decodes**: from the layer-0
**measured syndrome only** it outputs a single score

```
sigmoid(confidence_logit) = P(offline classifier correct | measured syndrome)
```

— the probability that, once the readout layer exists and the trained offline
4-class classifier (`../offline`, e.g. the 20260630 even2 checkpoints) runs on
the full record, its decode will match the truth. Threshold the score to
accept/abort shots in real time; the offline net remains the actual decoder on
accepted shots.

## Input representation (`even1`)

The offline `even2` classifier uses the dense compact even-grid: X and Z checks
combined at their natural positions on the `(d+1) x (d+1)` even-coordinate
grid, 2 channels = the record layers (measured, readout). The online input is
**channel 0 of exactly that tensor** (`data.py` builds `even2` via the offline
dataloader and slices `[:, :1]`), so:

- format is bit-identical to what the offline classifier sees in its measured
  channel — no independent reimplementation to drift;
- the readout layer (channel 1) is withheld by construction — it is precisely
  the future information the gate must not see.

Input shape: `(1, d+1, d+1)`. Target: `offline_agree` ∈ {0, 1}
(True = offline classifier decoded correctly), trained with **plain BCE** —
a proper scoring rule, so the sigmoid stays calibrated (that calibration IS the
postselection signal; same argument as plain CE for the offline decoder).
`--balanced-bce` exists but is usually not wanted. Watch `recall_wrong` in the
log: the agree class dominates (~0.93–0.98 for d=5–11 at p=q=0.1), so plain
accuracy ≈ the prior.

## Pipeline

```
stage A  20260702_online/run_generate.py      fresh offline-format shots (seeds disjoint from 20260624)
stage B  online/generate_online_data.py       + offline_logits / offline_pred / offline_agree
stage 3  online/train.py                      measured even-grid -> BCE on offline_agree
```

```bash
# stage 3 (after the 20260702_online data lands):
python logical_bell_stim/online/train.py \
  "/scratch/gpfs/SARANGG/hc3285/logical_bell_stim/20260702_online/online_data/d5/frameI/bell_online_d5_*.npz" \
  --output .../d5_bell_online.pt \
  --depth 6 --head-hidden-layers 2 --head-hidden-channels 256 --head-norm \
  --epochs 10 --batch-size 8192 --device cuda --amp bf16 --channels-last --compile --auto-resume
```

The deployment figure of merit is the retention/error trade-off: sweep a
threshold τ on the score, `retention(τ) = P(score ≥ τ)` vs
`LER(τ) = 1 - mean(offline_agree | score ≥ τ)` — computable from the stored
bits + the gate's scores (evaluation script TBD).

## Files

- `generate_online_data.py` — stage B: run the trained offline classifier over
  offline-format shots, store its decode + the `offline_agree` correctness bit.
- `data.py` — streaming dataset: offline `even2` reduction sliced to channel 0
  (measured), target `offline_agree`. Reuses the offline loader machinery.
- `model.py` — 2D ResNet with the offline backbone blocks (imported, not
  copied) and a single-logit head: `forward(x) -> {"confidence_logit": (batch,)}`.
- `train.py` — BCE training; mirrors `offline/train.py` conventions
  (`--auto-resume`, AMP, channels-last, `--epoch-num-chunks`, file-level val
  split, `.last.pt` rolling checkpoint + `.json` sidecar).

## Environment

- GPU training + stage B: `neural_qec` conda env (py3.12, torch+cuda; has stim
  for layout-cache misses). The package needs py3.10+ (`zip(strict=True)`).
