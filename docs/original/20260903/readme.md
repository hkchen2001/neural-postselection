# 20260903 — st_attn gate trained on the PERFECT-READOUT R = d set

## Task

Train the 20260828 `st_attn` gate again, at d = 5, 7, 9, with **one thing changed**:
the training set is `20260902/data_pf_p025` (p = q = 0.025, **p_readout = 0**)
instead of `20260824/data` (p = q = p_readout = 0.025). Architecture, objective,
input flags, epochs, seed, batch ladder, lr and weight decay are all held at the
20260828 values.

Nothing under `20260824/`–`20260902/` is modified, and the 20260828 gates are
untouched — this run writes to its own `OUT_DIR`.

## Why — this changes the label only, not the input

The readout error `r` enters `layer T = M·r ^ m_T` and appears in **no other
layer**. The gate drops both boundary layers, so its visible volume is layers
1 … T−1, which depend on e₂…e_T and m₁…m_T and not on `r`. Setting p_readout = 0
therefore leaves the input distribution exactly where it was and moves only
`y_correct` — whether MWPM recovered the observable.

So this run asks a single question: **does a gate asked to predict the
perfect-readout outcome learn something the 20260828 gate could not?** The
20260828 gate was trained to predict an event that partly depends on a fault it is
structurally blind to; a fraction of its label noise is irreducible. Removing `r`
removes that fraction.

This is step 2 of `20260902/readme.md`'s next-steps list. Step 1 there (sweeping the
existing gates at `P_READOUT=0`, no training) answers the fault-source-alignment
question on its own; this run is the version where the gate's *label* matches the
perfect-readout circuit too.

Smoke check 6/6b below measures the premise rather than asserting it.

## Data — already generated and verified

`/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260902/data_pf_p025/`,
job 13361750, complete 2026-09-02 (8.1 min, 300/300 parts, 8.3 GB):

| d | parts | shots | delivered LER | noisy-readout LER |
|---|---|---|---|---|
| 5 | 100 | 1e8 | 0.047337 | 0.058731 |
| 7 | 100 | 1e8 | 0.037747 | 0.044545 |
| 9 | 100 | 1e8 | 0.030278 | 0.034739 |

Wrong-shot budget 4.73M / 3.77M / 3.03M per distance — more than the noisy-readout
set had per unit of *rarity*, and far above the R = 3 p = 0.025 set (0.83M at d = 9)
that trained fine under balanced BCE, so per-batch loss statistics are not a concern.

This run writes only checkpoints (~87 MB per distance, 260 MB total). Scratch has
934 GB free.

## Code — none new for the training

`20260824/train_attn_mig.slurm` already reads `DATA_DIR`, `P`, `Q`, `P_READOUT`,
`ARCH`, `DISTANCE`, `EPOCHS` and `OUT_DIR` from the environment
(`train_attn_mig.slurm:33-39`), and its `st_attn` batch ladder branches on `ARCH`
(`:48-54`). This run is that script with three env vars changed against 20260828 —
`DATA_DIR`, `P_READOUT`, `OUT_DIR`.

`OUT_DIR` **must** be overridden: the checkpoint filename is `d{d}_st_attn.pt`
either way, so the default would overwrite the gates 20260828–20260831 were
measured on.

| file | what it is |
|---|---|
| `smoke_train_pf.py` | pre-submission proof of the glob, the loader tensor, the model build, the new OUT_DIR — and of the same-input/different-label premise |

## Configuration — 20260828 with the readout rate changed

| | 20260828 (done, 13112723/24/25) | this run |
|---|---|---|
| data | `20260824/data` (ro = 0.025) | **`20260902/data_pf_p025` (ro = 0)** |
| arch / params | `st_attn`, 5,405,697 | same |
| objective | balanced BCE on `y_correct` | same |
| input | `--drop-initial-layer --drop-final-layer` | same |
| epochs / seed | 4 / 1 | same |
| batch (d5/d7/d9) | 4096 / 2048 / 1024 | same |
| lr / wd | 3e-4 / 1e-4 | same |
| out | `20260828/models_st_p025` | **`20260903/models_st_pf_p025`** |

The batch ladder carries over without re-probing because the input volume is
identical — same detector count, same tensor shape, same dtype.

## Smoke (2026-09-03, pre-submission)

`DISTANCE={5,7,9} python 20260903/smoke_train_pf.py`, on CPU, **13/13 PASS at every
distance**. It drives the same `expand_paths` / `split_train_val` /
`build_dataloader` / `model_st` imports `train_attn.py` uses, so it tests the real
path rather than a restatement of it:

| check | d=5 | d=7 | d=9 |
|---|---|---|---|
| glob → 100 parts, 90 train / 10 val | pass | pass | pass |
| every file carries `_ro0.0_`; none is a `_ro0.025_` / `_ro0.02_` file | pass | pass | pass |
| loader tensor shape (B,1,R+1−2,d−1,d) | (64,1,4,4,5) | (64,1,6,6,7) | (64,1,8,8,9) |
| both boundary layers dropped | T=4 of 6 | T=6 of 8 | T=8 of 10 |
| detector volume not vacuous | 0.1199 | 0.1344 | 0.1287 |
| labels not degenerate (4096 shots) | 0.9517 | 0.9609 | 0.9719 |
| st_attn builds with the 20260828 config | 5,405,697 | same | same |
| forward pass finite | pass | pass | pass |
| OUT_DIR writable, and not a 20260828/20260824 dir | pass | pass | pass |

### The premise, measured (checks 6 / 6b)

200,000 shots from `ID1` of each set, through the same
`drop_initial + drop_final` loader:

| d | firing rate, ro = 0 | firing rate, ro = 0.025 | difference |
|---|---|---|---|
| 5 | 0.12480 | 0.12480 | +4.7e-6 |
| 7 | 0.12692 | 0.12691 | +1.0e-5 |
| 9 | 0.12814 | 0.12816 | −2.1e-5 |

| d | 1 − label rate, ro = 0 | 1 − label rate, ro = 0.025 |
|---|---|---|
| 5 | 0.04776 (LER 0.04734) | 0.05852 (LER 0.05873) |
| 7 | 0.03768 (LER 0.03775) | 0.04436 (LER 0.04455) |
| 9 | 0.03005 (LER 0.03028) | 0.03496 (LER 0.03474) |

The visible input agrees to ~1e-5 — the residual is independent-sampling noise
between two differently-seeded sets, not a rate difference — while the label moves
by the full LER gap. That is the claim, measured, not asserted.

> A note on check 3b: at these rates a 64-shot batch has a ~14 % chance of
> containing no wrong shot at d = 9, so the label check draws 4096 shots. The
> 20260828 smoke's 64-shot version passed at d = 9 by luck.

## Sizing

Walls from the measured 20260828 runs (`sacct` on 13112723/24/25), which had the
same shot count, tensor and batch:

| d | batch | measured 20260828 elapsed | wall to request |
|---|---|---|---|
| 5 | 4096 | 7 h 10 m | 24 h |
| 7 | 2048 | 18 h 48 m | 24 h |
| 9 | 1024 | 44 h 15 m | 72 h |

~70 GPU-hours on `mig`, three jobs. `--auto-resume` covers a wall kill: resubmit
the identical line under a NEW `-J` (`%x` logging means a repeated name overwrites
the previous log) and it continues from the last completed epoch.

## SLURM

`20260824/train_attn_mig.slurm` unchanged: partition `mig`, `--constraint=rh9`,
one node, `--cpus-per-task=1`, `--mem=16G`, `--gres=gpu:1`.

Three independent jobs, one per distance — no communication between them. They are
written as three `sbatch` lines rather than an `--array` only because the walls
differ (24 / 24 / 72 h) and the script takes `DISTANCE` by name.

`logs/` and `models_st_pf_p025/` must exist before submission: SLURM opens
`--output` *before* the batch script runs, so a batch script cannot create its own
log directory.

### Submit

```bash
S=/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation
mkdir -p $S/20260903/logs $S/20260903/models_st_pf_p025
cd /home/hc3285/EA_partial_gap_estimation

# d=5 and d=7 fit one 24 h wall
for d in 5 7; do
  DISTANCE=$d ARCH=st_attn EPOCHS=4 P=0.025 Q=0.025 P_READOUT=0.0 \
    DATA_DIR=$S/20260902/data_pf_p025 \
    OUT_DIR=$S/20260903/models_st_pf_p025 \
    sbatch --output=$S/20260903/logs/%x.txt -J l0pf025_d$d \
      20260824/train_attn_mig.slurm
done

# d=9 needs ~44 h -> 72 h wall
DISTANCE=9 ARCH=st_attn EPOCHS=4 P=0.025 Q=0.025 P_READOUT=0.0 \
  DATA_DIR=$S/20260902/data_pf_p025 \
  OUT_DIR=$S/20260903/models_st_pf_p025 \
  sbatch --output=$S/20260903/logs/%x.txt -J l0pf025_d9 --time=72:00:00 \
    20260824/train_attn_mig.slurm
```

### Submitted (2026-09-03)

| job | name | d | epochs | batch | wall | expected |
|---|---|---|---|---|---|---|
| **13407431** | `l0pf025_d5` | 5 | 4 | 4096 | 24 h | ~7.2 h |
| **13407432** | `l0pf025_d7` | 7 | 4 | 2048 | 24 h | ~18.8 h |
| **13407433** | `l0pf025_d9` | 9 | 4 | 1024 | 72 h | ~44.3 h |

All three on `mig`, writing to `20260903/models_st_pf_p025/`, so the 20260828
p = 0.025 gates and the 20260824 p = 0.02 gates are untouched.

**4 epochs, not 8, deliberately.** The 20260828 gates this run is read against are
4-epoch checkpoints, so training longer here would confound the label change with
twice the budget — and the label change is the whole measurement. It is also
already near-converged: the 20260828 val loss moved −1.8e-4 (d = 5), −5.8e-5
(d = 7) and −1.4e-3 (d = 9) over epoch 3 → 4. At 8 epochs d = 9 would need
88.5 h, i.e. two walls and an `--auto-resume` resubmit.

### `P_READOUT=0.0`, never `P_READOUT=0`

`train_attn_mig.slurm:90` builds the glob from the **literal shell string**,
`d${DISTANCE}_p${P}_q${Q}_ro${P_READOUT}_ID*.npz`. The parts on disk are named
`_ro0.0_`, so passing `0` builds `_ro0_ID*` and matches nothing — the job would die
on an empty file list. Same trap as the generation step in `20260902/readme.md`.

## Output

- Checkpoints: `<run>/models_st_pf_p025/d{5,7,9}_st_attn.pt` (best), `.last.pt`
  (rolling, for `--auto-resume`), `.json` (best loss, arch, param count)
- Logs: `<run>/logs/l0pf025_d{5,7,9}.txt`
- `<run>` = `/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260903`

**Check while it runs:** the log header must read `p_readout=0.0` and
`data_dir=.../20260902/data_pf_p025`. Epoch-1 `val_acc` should land near the
20260828 values (0.7355 / 0.7463 / 0.7311) — the task is the same shape, only
cleaner.

## Environment

    module load anaconda3/2025.6
    conda activate neural_qec        # torch + the neural_postselection package

## Next (not prepared)

1. **Sweep these gates** with `20260826/postselect_logit_sweep_p025.slurm`, which
   already takes `P_READOUT`, `CKPT` and `DATA_GLOB` as env vars (`:52-57`) —
   `DATA_GLOB` must be pointed at `20260902/data_pf_p025` explicitly, since its
   default is built from `RUN_SRC/data`.
2. **Read against 20260828 at matched acceptance.** Better here means part of the
   20260828 gate's ceiling was irreducible label noise from the invisible readout;
   equal means the gate had already learned everything the visible volume affords.
