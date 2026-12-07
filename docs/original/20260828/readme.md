# 20260828 — p = 0.025 training, streamed low-p evaluation, and a depth-3 dataset

Three independent pieces of work in this directory:

1. **First job** — train the attention gate on the p = 0.025 data, so that point
   stops being a zero-shot transfer.
2. **Second job** — apply the existing p = 0.02 gates, unchanged, at p = 0.01 and
   p = 0.005, with shots **streamed** rather than stored.
3. **Third job** — generate a dataset with the round count R decoupled from d
   (R = 3 at every distance), for the MBQC many-thin-slices vs few-thick-chunks
   question.

---

# First job — st_attn trained *at* p = 0.025

## Task

Train the same attention gate that exists at p = 0.02 — `st_attn`, 5,405,697
parameters, `20260824/model_st.py` — on the p = q = p_readout = 0.025 dataset, so
that the p = 0.025 postselection point is measured **in distribution** instead of
by transfer.

Nothing under `20260824/`, `20260825/` or `20260826/` is modified. 20260824
supplies the data, the model code and the training script; everything written
today lands here.

## Why this run exists

20260826 measured p = 0.025 by applying the p = 0.02 gates unchanged. That is a
transfer test, and it is the weaker of the two things one might mean by
"the gate at p = 0.025":

| | 20260826 (done) | this run |
|---|---|---|
| trained at | 0.02 | **0.025** |
| evaluated at | 0.025 | 0.025 |
| answers | does the gate survive off-distribution | how much gain is available at this rate |

The p = 0.025 arm was proposed in `20260825/readme.md` ("Second job") and never
submitted, so no p = 0.025 checkpoint has ever existed — see **Prior state**.

**One caveat against assuming transfer is the whole story.** Every gain number in
the 20260826 table is read at *fixed acceptance*, i.e. off the gate's ranking of
shots, and a pure calibration mismatch is a monotone reparametrisation of the
logit that leaves that ranking untouched. The 20260826 sweep does show a large
calibration shift (acceptance at threshold 0 drops from 0.77/0.80/0.86 to
0.65/0.61/0.61), but that shift alone cannot move a fixed-acceptance number. So
the weaker gain at 0.025 is *not* automatically explained by "wrong rate"; it may
be that the regime is intrinsically harder (baseline Λ falls from 1.80/1.81 to
1.32/1.28 over the same distances). This run separates the two: if the
in-distribution gate reproduces the 20260826 gains, the weakness is the regime;
if it beats them, it was the transfer.

## Prior state (checked 2026-08-28, not assumed)

- `20260824/models_attn_p0.025/` is **empty** — created 2026-08-24 18:19, no files.
- The only jobs ever pointed at the p = 0.025 data were `l0attn_attn_p025_d{5,7,9}`
  (12907635-37, then 12907655-56), `cnn_attn`, 8 epochs. Every one was killed by a
  single scancel at 2026-08-24T18:26:36, six minutes in. Their logs stop at
  `auto-resume: no rolling checkpoint ...; starting from epoch=1`; no epoch line
  was ever written.
- The `st_attn` runs submitted twenty minutes later (12908250/51/52) were at
  p = 0.02.

## Data — complete, verified today

`/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260824/data/`,
generated 2026-08-24 by job 12904951:

| d | parts | shots | size |
|---|---|---|---|
| 5 | 100 | 1e8 | 947 MB |
| 7 | 100 | 1e8 | 2.5 GB |
| 9 | 100 | 1e8 | 5.3 GB |

Scratch has 1.3 TB free; this run writes only checkpoints (~87 MB per distance).

## Code — none new for the training

`20260824/train_attn_mig.slurm` is already parameterized by `P`/`Q`/`P_READOUT`,
`ARCH`, `DISTANCE`, `EPOCHS`, `OUT_DIR`, and its per-distance batch ladder already
branches on `ARCH=st_attn` (4096 / 2048 / 1024, measured on a 1g.10gb slice). The
p = 0.025 run is that script with three env vars changed, so the two rates differ
in exactly one variable.

`OUT_DIR` **must** be overridden: the checkpoint filename is `d{d}_st_attn.pt` at
either rate, so the default would overwrite the p = 0.02 gates that 20260825 and
20260826 were measured on.

| file | what it is |
|---|---|
| `smoke_train_p025.py` | pre-submission proof that the glob, the loader tensor, the model build and the new OUT_DIR are all correct at this rate |

## Configuration — the p = 0.02 run with the rate changed

| | p = 0.020 (done, 12908250/51/52) | p = 0.025 (this run) |
|---|---|---|
| arch / params | `st_attn`, 5,405,697 | same |
| objective | balanced BCE on `y_correct` | same |
| input | `--drop-initial-layer --drop-final-layer` | same |
| epochs / seed | 4 / 1 | same |
| batch (d5/d7/d9) | 4096 / 2048 / 1024 | same |
| lr / wd | 3e-4 / 1e-4 | same |
| h per epoch (d5/d7/d9) | 1.79 / 4.69 / ~10.9 | same (same shot count) |
| 4 epochs | 7.2 h / 18.8 h / ~44 h | same |
| wall | 24 h / 24 h / 72 h | same |

## Smoke (2026-08-28, pre-submission)

`DISTANCE={5,7,9} python 20260828/smoke_train_p025.py`, on CPU, **11/11 PASS at
every distance**. It drives the same `expand_paths` / `split_train_val` /
`build_dataloader` / `model_st` imports `train_attn.py` uses, so it tests the real
path rather than a restatement of it:

| check | d=5 | d=7 | d=9 |
|---|---|---|---|
| glob -> 100 parts, 90 train / 10 val | pass | pass | pass |
| every file carries the 0.025 rate; none is a p=0.02 file | pass | pass | pass |
| loader tensor shape (B,1,R+1-2,d-1,d) | (64,1,4,4,5) | (64,1,6,6,7) | (64,1,8,8,9) |
| both boundary layers dropped | T=4 of 6 | T=6 of 8 | T=8 of 10 |
| detector volume not vacuous | 0.1199 | 0.1344 | 0.1287 |
| labels not degenerate | 0.9219 | 0.9375 | 0.9531 |
| st_attn builds with the p=0.02 config | 5,405,697 | same | same |
| forward pass finite | pass | pass | pass |
| OUT_DIR writable, and *not* the p=0.02 dir | pass | pass | pass |

The firing rates are the p = 0.025 ones (the p = 0.02 loader gives 0.1049 at d=5),
so the loader really is reading the harsher set.

## Submit

`logs/` and `models_st_p025/` already exist — SLURM opens `--output` *before* the
batch script runs, so a batch script cannot create its own log directory (the trap
20260826 hit). Recreate them first if this run directory is ever cleaned:

```bash
S=/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation
mkdir -p $S/20260828/logs $S/20260828/models_st_p025
cd /home/hc3285/EA_partial_gap_estimation

# d=5 and d=7 fit one 24 h wall
for d in 5 7; do
  DISTANCE=$d ARCH=st_attn EPOCHS=4 P=0.025 Q=0.025 P_READOUT=0.025 \
    OUT_DIR=$S/20260828/models_st_p025 \
    sbatch --output=$S/20260828/logs/%x.txt -J l0st025_d$d \
      20260824/train_attn_mig.slurm
done

# d=9 needs ~44 h -> 72 h wall
DISTANCE=9 ARCH=st_attn EPOCHS=4 P=0.025 Q=0.025 P_READOUT=0.025 \
  OUT_DIR=$S/20260828/models_st_p025 \
  sbatch --output=$S/20260828/logs/%x.txt -J l0st025_d9 --time=72:00:00 \
    20260824/train_attn_mig.slurm
```

`--auto-resume` covers a wall kill: resubmit the identical line under a NEW `-J`
(`%x` logging means a repeated name overwrites the previous log) and it continues
from the last completed epoch.

### Submitted (2026-08-28)

| job | name | d | epochs | batch | wall | expected |
|---|---|---|---|---|---|---|
| **13112723** | `l0st025_d5` | 5 | 4 | 4096 | 24 h | ~7.2 h |
| **13112724** | `l0st025_d7` | 7 | 4 | 2048 | 24 h | ~18.8 h |
| **13112725** | `l0st025_d9` | 9 | 4 | 1024 | 72 h | ~44 h |

All three on `mig`, writing to `20260828/models_st_p025/` so the p = 0.02 gates
under `20260824/models_st/` are untouched.

## Then — the evaluation

Once the checkpoints exist, the sweep is 20260826's, with the identity proof
swapped back to the same-p one because gate and data now share a rate:

```bash
S=/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation
for d in 5 7 9; do
  DISTANCE=$d P=0.025 TAG=st_attn ARCH=st_attn \
    CKPT=$S/20260828/models_st_p025/d${d}_st_attn.pt \
    IDENTITY_TEST=20260825/test_input_identity.py \
    sbatch -J st025in_d$d 20260826/postselect_logit_sweep_p025.slurm
done
```

Read against the 20260826 zero-shot table at the same acceptances (1.60 / 2.05 /
3.01 / 4.01x at d=5 up to 1.76 / 2.52 / 4.39 / 7.09x at d=9). Equal means the
0.025 regime is intrinsically harder; better means the transfer was the cost.

## Cost

Training: 7.2 + 18.8 + 44 = **70 GPU-hours** on mig, three jobs.
Evaluation afterwards: ~8 / 20 / 43 min, as measured in 20260826.

## Environment

    module load anaconda3/2025.6
    conda activate neural_qec

---

# Second job — the p = 0.02 gate at p = 0.01 and p = 0.005, streamed

## Task

Apply the three p = 0.02 `st_attn` gates unchanged at **p = q = p_readout = 0.01
and 0.005** and sweep the log-odds threshold, to measure how much postselection
gain is available as the physical error rate drops well below the p = 0.02 the
gate was trained at. Zero-shot: no retraining, no fine-tuning, no recalibration.

The gates are the frozen 20260826 snapshots (`d5`/`d9` epoch 4, `d7` epoch 3), so
this shares its checkpoints with the p = 0.025 transfer test and the two are
directly comparable.

## Why streamed, and not a dataset

At these rates the baseline LER collapses, so the shot count is set by how many
**wrong** shots survive a deep cut — not by anything to do with storage. Measured
today (`probe_low_p.py`, single core):

| p | d | LER | ± | sample+decode rate |
|---|---|---|---|---|
| 0.01 | 5 | 3.325e-3 | 4.1e-5 | 431k/s |
| 0.01 | 7 | 6.645e-4 | 1.8e-5 | 157k/s |
| 0.01 | 9 | 1.147e-4 | 5.4e-6 | 72k/s |
| 0.005 | 5 | 3.790e-4 | 9.7e-6 | 636k/s |
| 0.005 | 7 | 2.812e-5 | 1.9e-6 | 239k/s |
| 0.005 | 9 | 1.750e-6 | 4.7e-7 | 111k/s |

A d = 9 measurement at p = 0.005 needs ~1e9 shots to see a few thousand failures;
as stored shards that is ~50 GB per distance for a tally that is a few hundred
integers. And sampling is **not** the bottleneck — 72-636k shots/s against a gate
that scores at 21-64k/s — so generating on the fly costs nothing and the dataset
step disappears. Shots are sampled, decoded, scored and discarded; only the
20260704 two-CDF tally is kept.

## Code

| file | what it is |
|---|---|
| `probe_low_p.py` | the LER + throughput measurement above, which sizes the walls |
| `postselect_stream_lowp.py` | the streaming sweep |
| `test_stream_identity.py` | the input-identity proof, streaming version |
| `postselect_stream_lowp.slurm` | the job; runs the proof first, `set -e` aborts on failure |

Nothing about the physics is reimplemented. The circuit is
`20260824/build_circuit.build_circuit` — the generator's own builder; the sampler
seed convention is `gen_dataset.make_part`'s `seed * 1_000_003 + d`; labels come
from the same `pymatching.Matching.from_detector_error_model`; the detector-volume
→ tensor transform is the **training loader's own** `_materialize_batch`, driven
by the checkpoint's stored `drop_final_layer` / `drop_initial_layer` / `pf_bulk`;
the model is rebuilt by 20260825's `load_checkpoint_arch`; and the tally
arithmetic and output schema are 20260806's `write_summary`, imported.

### The environment split — measured, and it matters

The dataset was generated in `quantum_env` (stim 1.15.0, pymatching 2.3.1). The
streaming job needs torch, so it runs in `neural_qec` (stim 1.16.0, pymatching
2.4.0). Three measurements, 2026-08-28, settle what that costs:

| question | result |
|---|---|
| does the generator's seed convention reproduce a stored part? | **yes, bitwise** — under stim 1.15.0, streaming with `seed*1_000_003+d` reproduced d5 part ID1's detectors, labels, predictions and observables exactly (100k shots) |
| is the circuit the same under both stim versions? | **yes** — circuit and DEM md5 identical at d = 5/7/9 |
| is the decoder the same under both pymatching versions? | **yes, bitwise** — pymatching 2.4.0 reproduced the stored predictions on 200k stored detectors at d = 5/7/9 |

So the only thing that differs across the two environments is stim's RNG stream,
which matters for reproducing a *specific* stored part and not at all for drawing
fresh shots at a new rate. The first attempt at the identity proof asserted
bitwise part reproduction *in-env* and failed for exactly this reason; it is
recorded here rather than quietly dropped, and the check was replaced by the
version-independent pair (label-path identity, and fresh-sampling agreement with
the stored part's firing rate and LER within statistics).

## Input-identity proof — 18/18 PASS at every distance

`DISTANCE={5,7,9} P={0.005,0.01} python 20260828/test_stream_identity.py`,
measured 2026-08-28 (d5 at p=0.005, d7 at p=0.01, d9 at p=0.005):

| check | d=5 | d=7 | d=9 |
|---|---|---|---|
| 1. p=0.02 circuit md5 == generator env's | 346c29f70c38 | 2f9c27f986d5 | 75177507f738 |
| 1b. DEM md5 == generator env's | 13325af19591 | 83c44da07365 | dbc245d5130c |
| 1c. detector count == dataset's | 120 | 336 | 720 |
| 2. decoding stored detectors reproduces stored predictions, bitwise | 200k | 200k | 200k |
| 2b. and therefore the stored labels | pass | pass | pass |
| 3. streaming tensor == file-loader tensor, bitwise | (256,1,4,4,5) | (256,1,6,6,7) | (256,1,8,8,9) |
| 4. **logit identity** | `max\|dz\| = 0.00e+00` | `0.00e+00` | `0.00e+00` |
| 5. weights == ckpt `uncompiled_model_state_dict` | 86 tensors | 86 | 86 |
| 6. both boundary layers dropped, per ckpt train_args | T=4 of 6 | T=6 of 8 | T=8 of 10 |
| 7b. low-p firing **below** the p=0.02 rate | 0.0258 vs 0.0967 | 0.0523 vs 0.0999 | 0.0272 vs 0.1017 |
| 7c. low-p LER below the p=0.02 LER | 4.2e-4 vs 3.0e-2 | 6.7e-4 vs 1.7e-2 | 0 vs 9.4e-3 |
| 8. fresh p=0.02 sampling reproduces stored firing rate | 0.09651 / 0.09666 | 0.09979 / 0.09992 | 0.10171 / 0.10168 |
| 8b. and the stored LER | 1.0σ | 0.9σ | 0.4σ |

Check 7c at d=9, p=0.005 returned **zero** failures in 200k shots — consistent
with LER 1.75e-6 (0.35 expected) and a preview of the statistics problem below.

## The threshold grid had to change

The 20260806 default is 15 points over [-10, 10]. At these rates the gate's logits
compress into a narrow high band — measured at d=9, p=0.005: mean +3.12,
range [+1.97, +3.26] — so that grid puts **one or two** points inside the entire
occupied range and the acceptance curve cannot be interpolated at all. A first
smoke at d=5, p=0.01 showed it directly: acceptance fell 0.87 → 0.13 → 0.00
between three adjacent thresholds.

`N_THRESH` therefore defaults to **401** over the same [-10, 10] (spacing 0.05).
The cost is nothing — the tally is 401 integers — and the job prints a strided
table plus the interpolated fixed-acceptance gains, so the log is readable.
**Pooled tallies must share the grid**, so do not vary `N_THRESH`/`LOGIT_*`
between seeds of the same cell.

## Smoke — the driver, run for real

`DISTANCE=5 P=0.01 SHOTS=2e6`, 31 s, complete tally written:

```
streamed 2,000,000 shots at p=0.01; 6,719 wrong; baseline error = 0.0033595
  acc=90%  error=9.9687e-04  gain=  3.37x  (kept_wrong~1,794, rel.err 2.4%)
  acc=80%  error=8.4821e-04  gain=  3.96x  (kept_wrong~1,357, rel.err 2.7%)
  acc=60%  error=6.9647e-04  gain=  4.82x  (kept_wrong~836, rel.err 3.5%)
  acc=40%  error=6.0282e-04  gain=  5.57x  (kept_wrong~483, rel.err 4.6%)
```

The baseline reproduces the probe's 3.325e-3, and the gain is already **above**
the p = 0.02 d=5 row (1.94 / 2.57 / 3.76 / 4.74x) at every acceptance. That is a
smoke, not the measurement — 2e6 shots — but it fixes the sign of the effect.

## Measured throughput, and what it costs

Streaming rate on a **1g.10gb mig slice** (`srun --partition=mig`, job 13112209,
batch 4096, 1e6 shots per distance), which is the tier every job below runs on:

| d | mig rate | (full A100, for reference) |
|---|---|---|
| 5 | **24.8k shots/s** | 64k/s |
| 7 | **9.4k shots/s** | 43k/s |
| 9 | **4.3k shots/s** | 21k/s |

Streaming on mig is still faster than the 20260826 file-based sweeps there
(23.5k / 9.5 / 4.4k per second) despite sampling and decoding every shot, because
no shard is decompressed. The A100 column is measurement provenance only — an
earlier draft sized these walls by scaling A100 numbers with a guess, which was
25-30% optimistic at d = 7 and d = 9; the table below uses the mig measurement.

Each job stops cleanly at `TIME_LIMIT_SEC` (wall − 5 min) and writes a complete
tally at whatever shot count it reached, so a misestimate costs precision, not the
run. Assumed gains for the sizing: 6 / 8 / 11 at p = 0.01 and 8 / 12 / 16 at
p = 0.005, from the measured d=5 trend.

| cell | wall | shots | wrong | kept @40% acc | rel. err |
|---|---|---|---|---|---|
| d5, p=0.01 | 1 h | 8.9e7 | 3.0e5 | ~19,800 | 0.7% |
| d7, p=0.01 | 2 h | 6.8e7 | 4.5e4 | ~2,250 | 2.1% |
| d9, p=0.01 | 18 h | 2.8e8 | 3.2e4 | ~1,160 | 2.9% |
| d5, p=0.005 | 1 h | 8.9e7 | 3.4e4 | ~1,690 | 2.4% |
| d7, p=0.005 | 2 × 16 h | 1.1e9 | 3.0e4 | ~1,010 | 3.1% |
| d9, p=0.005 | 4 × 24 h | 1.5e9 | ~2,610 | ~65 | **12.4%** |

Two cells needed more than one wall at the measured rate, and are seed-split
rather than given a longer one: d=7 at p=0.005 wants 32 h, so it runs as two 16 h
jobs; d=9 at p=0.005 is discussed below.

**The d=9, p=0.005 cell cannot be measured at deep cuts.** At LER 1.75e-6 a
40%-acceptance point needs ~2e10 shots for a 3% bar — ~1,300 mig-hours. Four
pooled seeds give ~12% at 40% acceptance but a solid **~3.3% at 90%**, so read
that cell at light cuts and treat the deep ones as indicative. Two seeds instead
of four saves 48 h and costs ~17% / ~4.7% respectively. More seeds can be added at
any time: the 20260704 schema is additive, so tallies pool by summing `n_total`,
`n_correct`, `n_kept`, `n_kept_correct`.

## Submit

`logs/` and `eval/` are created by the batch script, but SLURM opens `--output`
before the script runs, so `logs/` must exist first:

```bash
S=/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation
mkdir -p $S/20260828/logs $S/20260828/eval
cd /home/hc3285/EA_partial_gap_estimation

# p = 0.01 -- one job per distance
DISTANCE=5 P=0.01 sbatch -J lp01_d5 --time=01:00:00 20260828/postselect_stream_lowp.slurm
DISTANCE=7 P=0.01 sbatch -J lp01_d7 --time=02:00:00 20260828/postselect_stream_lowp.slurm
DISTANCE=9 P=0.01 sbatch -J lp01_d9 --time=18:00:00 20260828/postselect_stream_lowp.slurm

# p = 0.005 -- d7 seed-split two ways, d9 four ways, each pooled
DISTANCE=5 P=0.005 sbatch -J lp005_d5 --time=01:00:00 20260828/postselect_stream_lowp.slurm
for s in 1 2; do
  DISTANCE=7 P=0.005 SEED=$s sbatch -J lp005_d7_s$s --time=16:00:00 \
    20260828/postselect_stream_lowp.slurm
done
for s in 1 2 3 4; do
  DISTANCE=9 P=0.005 SEED=$s sbatch -J lp005_d9_s$s --time=24:00:00 \
    20260828/postselect_stream_lowp.slurm
done
```

Total **~150 mig-hours across 10 jobs**, of which the d=9 p=0.005 cell is 96.
Drop that cell to two seeds for ~102 h if a ~17% deep-cut bar there is acceptable
(its light-cut points stay good either way).

All ten run on **mig** — 1 GPU, 1 core, 16 G, `rh9`. Nothing here asks for a full
A100: the largest cell is 24 h on a slice that schedules in seconds, against an
A100 queue measured in many hours.

Distinct `-J` per job: `%x` logging means a repeated name overwrites another job's
log. Each job's tally filename carries its rate and seed
(`d{d}_st_attn_p{rate}_s{seed}_logit_tally.npz`), so nothing collides.

### Submitted (2026-08-28)

| job | name | cell | wall |
|---|---|---|---|
| **13112728** | `lp01_d5` | d5, p=0.01 | 1 h |
| **13112729** | `lp01_d7` | d7, p=0.01 | 2 h |
| **13112730** | `lp01_d9` | d9, p=0.01 | 18 h |
| **13112731** | `lp005_d5` | d5, p=0.005 | 1 h |
| **13112732**, **13112733** | `lp005_d7_s{1,2}` | d7, p=0.005 | 16 h each |
| **13112734**-**13112737** | `lp005_d9_s{1..4}` | d9, p=0.005 | 24 h each |

The identity proof was confirmed to run and pass **in production**, not only
interactively: 13112728's log shows the wall-time parse resolving
(`wall=3600s time_limit=3300s`) and all 18 checks passing, including
`logit identity max|dz| = 0.00e+00`, before the sweep started.

## Output

- Tallies: `<run>/eval/d{d}_st_attn_p{01,005}_s{seed}_logit_tally.npz`
- Logs: `<run>/logs/{lp01_d5,lp01_d7,lp01_d9,lp005_d5,lp005_d7_s1..2,lp005_d9_s1..4}.txt`
- `<run>` = `/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260828`

## What to read out of it

Against the same gates at their own rate and at p = 0.025, all at fixed acceptance:

| d | p=0.025 (zero-shot) | p=0.02 (in-distribution) | p=0.01 | p=0.005 |
|---|---|---|---|---|
| 5 | 4.01x | 4.74x | this run (smoke: 5.57x) | this run |
| 7 | 5.65x | 7.82x | this run | this run |
| 9 | 7.09x | 11.71x | this run | this run |

(gain at 40% acceptance; the p=0.02 column is in-distribution, the rest zero-shot)

The question is whether the gain keeps growing as p falls — the direction the
20260725 teleport-postselection result showed, where the improvement grew as p
dropped — and whether the d-slope steepening survives, or whether the gate runs
out of signal once the syndrome volume is nearly empty, as the 20260819 depth-1
chain result found once the seam was empty.

## Environment

    module load anaconda3/2025.6
    conda activate neural_qec

stim 1.16.0, pymatching 2.4.0, torch 2.12.0+cu130 — see **The environment split**
above for why these differ from the generator's and why it is safe.

---

# Third job — depth-3 dataset: R decoupled from d

## Task

Generate the same logical-|0> noisy-readout dataset at d = 5, 7, 9 with the number
of syndrome-extraction rounds fixed at **R = 3** instead of R = d. Detector layers
= R+1 = 4; with `--drop-initial-layer --drop-final-layer` the gate sees **T = 2**
layers, besides the final readout layer it is never shown.

## Why — MBQC slicing

The question this feeds is whether a circuit is better cut into **many thin slices
or few thick chunks**, when each piece is postselected. R = d (the 20260824 set)
is the thick-chunk end: the time extent grows with the code distance, so a gate
sees a deep volume. R = 3 is a thin slice held fixed while d grows, so the visible
volume gets *wider* with d but never deeper.

That difference is not cosmetic for postselection. At R = d the invisible readout
layer is one of d+1 layers; at R = 3 it is one of four, so the share of the error
budget the gate structurally cannot see is much larger, and its ceiling should be
correspondingly lower. Measuring how the achievable gain moves between the two is
the point.

A sweep over R at fixed d is the natural continuation — `--rounds` is a plain flag,
so R ∈ {3, 5, 7, 9} at d = 9 is the same script run four times into the same
directory (the filename carries R, so they cannot collide).

## Code — why a new generator rather than a flag on the old one

`20260824/build_circuit.py` already accepts `rounds`, and `detector_shape` too;
only the *generator* hard-coded R = d. It could not simply be monkeypatched:
`20260824/gen_dataset.py`'s `make_part` writes `"rounds": d` into every part's
`metadata_json` as a literal, so patching the circuit alone would have produced
R = 3 data carrying a metadata claim of R = d — files that lie about themselves.

| file | what it is |
|---|---|
| `gen_dataset_depth.py` | the generator, `--rounds` threaded through circuit, shape, metadata and filename |
| `verify_depth3.py` | circuit + dataset verification (below) |
| `probe_depth3.py` | LER / emptiness probe that sized this run |
| `gen_dataset_r3.slurm` | the job; runs the verification first, `set -e` aborts on failure |

The part-making body is otherwise 20260824's, unchanged. Filenames are
`d{d}_r{R}_p{p}_q{q}_ro{ro}_ID{seed}.npz` — the round count is in the name, so a
depth-R set can never be globbed alongside the R = d set by accident.

## Verification — measured, not read off the source

`verify_depth3.py --rounds 3`, **all checks PASS at d = 5, 7, 9**:

| check | result |
|---|---|
| 1. noiseless limit (p=q=ro=0) | no detector fires, observable never flips |
| 2. detector count == (R+1)(d−1)d | 80 / 168 / 288, volumes (4,4,5) / (4,6,7) / (4,8,9) |
| 2b. the circuit really has R rounds | 101 / 211 / 361 measurement records == R·n_checks + n_data (R = d would give 141 / 379 / 793) |
| 3a. data noise only | bulk layers fire; the final layer **never** does |
| 3b. measurement noise only | every layer can fire, including R+1 |
| 3c. readout noise only | bulk layers never fire; the final layer fires and flips Z_L |
| 3c-iii. that noise is invisible | the visible (T=2) volume fires in **zero** shots |

Check 2b initially failed for a wrong reason worth recording: stim merges the
per-check `MPP` appends of one round into a single instruction, so counting `MPP`
*instructions* returns R and proves nothing. Counting measurement **records**
is the check that actually distinguishes R = 3 from R = d.

Readback of a generated part (d=5, 200k shots): metadata `rounds=3`, stored volume
(200000, 4, 4, 5), detector count 80, `y_correct == (prediction == actual_logical)`
for every shot, per-layer firing 0.0856 / 0.1022 / 0.1022 / 0.0856 — flat in the
bulk, lower at the two ends, as the fault structure requires.

The training loader was checked too: `build_dataloader` on these files with both
boundary layers dropped yields **(64, 1, 2, 4, 5)** at d=5 and **(64, 1, 2, 8, 9)**
at d=9, and `st_attn` consumes a T=2 volume and returns finite logits at all three
distances (its time downsampling does not break at T=2).

## Measured rates and what to expect

`probe_depth3.py`, 2e6 shots per cell:

| p | d | LER (R=3) | LER (R=d, for comparison) | empty visible volume |
|---|---|---|---|---|
| 0.02 | 5 | 1.825e-2 | 2.972e-2 | 5.7% |
| 0.02 | 7 | 6.275e-3 | 1.658e-2 | 0.25% |
| 0.02 | 9 | 2.212e-3 | 9.395e-3 | 0.00% |
| 0.025 | 5 | 3.589e-2 | 5.864e-2 | 2.8% |
| 0.025 | 7 | 1.681e-2 | 4.452e-2 | 0.05% |
| 0.025 | 9 | 8.264e-3 | 3.478e-2 | 0.00% |
| 0.03 | 5 | 6.050e-2 | — | 1.4% |
| 0.03 | 7 | 3.648e-2 | — | 0.01% |
| 0.03 | 9 | 2.285e-2 | — | 0.00% |

Cleaner than R = d, as it must be with fewer rounds of noise, but nowhere near the
"too clean to train on" failure the 20260808 N=1 set hit: 1e8 shots gives 1.8e6 /
6.3e5 / 2.2e5 wrong shots at d = 5/7/9. **p = 0.02 is generated**, matching the
primary training set so R is the only variable; p = 0.025 or 0.03 is a one-flag
rerun into the same directory.

The 5.7% of d=5 shots whose entire visible volume is empty are shots the gate can
only answer from the prior — worth remembering when reading its calibration, and
a number that will grow as R shrinks further.

## Cost

~7 / 11 / 15 s per 1e6 shots per core (sample + decode + pack + compress), so
1e8 shots is 0.19 / 0.31 / 0.42 core-hours per distance — **a few minutes on 16
cores**, ~0.9 core-hours in total. Storage ~610 MB / 1.2 GB / 2.0 GB, **~3.8 GB**
for the three-distance set (smaller than 20260824's 8.3 GB because the volumes are
shorter). The 1 h wall follows 20260824's reasoning: a 24 h claim on a full `cpu`
partition cannot be backfilled and just waits behind `Reason=Priority`.

## Submit

```bash
cd /home/hc3285/EA_partial_gap_estimation
sbatch 20260828/gen_dataset_r3.slurm            # array 1-3 = d 5/7/9
```

Per-distance rerun, or another round count into the same directory:

```bash
DISTANCE=9 ROUNDS=5 sbatch --array=3 -J l0r5_gen 20260828/gen_dataset_r3.slurm
```

### Submitted (2026-08-28)

`l0r3_gen` = **13113384** (array 1-3 = d 5/7/9), R = 3, p = q = p_readout = 0.02,
1e8 shots per distance.

**DONE 2026-08-28** — 300/300 parts, 3e8 shots, **3.5 GB**, no failures. Walls
0.7 / 1.0 / 1.6 min at d = 5/7/9 (the 1 h claim was ~40x oversized; 15 min would
do for a rerun). Delivered LER **0.018176 / 0.006306 / 0.002203**, against the
probe's 1.825e-2 / 6.275e-3 / 2.212e-3 — agreeing to well within statistics, so
the generated set is the set that was probed.

## Data location

`/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260828/data_r3/`
Logs: `<run>/logs/l0r3_gen_{1,2,3}.txt`

Existing parts are skipped on a rerun and each part is written to a `.tmp<pid>`
name then `os.replace`d, so a file is either absent or complete and a resubmit
resumes.

## Environment

    module load anaconda3/2025.6
    conda activate quantum_env      # stim 1.15.0, pymatching 2.3.1
