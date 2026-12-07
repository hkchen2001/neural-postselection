# 20260922 — p-conditioned gates (film / head) trained on a NOISY-final-layer label, p = 0.025 … 0.005

## Task

Redo the 20260915 → 20260916 pipeline (label-stratified mixed-p collection, then FiLM /
head fine-tuning) with the training circuit's hidden final layer noisy: `p_readout = p`
instead of the perfect readout (`ro0`) the 20260915 shards carry.  Same five rates
{0.025, 0.02, 0.015, 0.01, 0.005}, same d = 5/7/9, same quotas (1e7 correct + 1e6
wrong per cell), same trainer, same arms.  Two deltas only:

1. **Label**: `stratified_data/collect_labeled.py --ro ${P}` (was `--ro 0.0`).
2. **Init**: fine-tune from the 20260828 noisy-readout gate
   (`$S/20260828/models_st_p025/d{d}_st_attn.pt`, p = q = p_readout = 0.025 = p_ref)
   instead of the 20260903 perfect-readout gate.

## Why (the train / eval mismatch, 2026-09-22)

The gate is scored on the MBQC chain, where every block sits between hidden noisy
seams and the chain is decoded jointly.  The 20260915 label is "isolated block with a
perfect readout boundary decoded correctly", under which a block with a clean visible
pair is as safe as an empty one — so the gate ties the empty bulk with many non-empty
blocks (20260919 read-out: 6–12 % of blocks rank strictly above the empty bulk and its
logit level is ~40 % of blocks, of which 2/3 are empties; the trivial-syndrome cut still
beats the 20 % cut at d5/p=0.005).  The blocks the gate wrongly trusts are the ones that
fail only in the chain (20260915).

The evidence that a hidden noisy end layer is the right fix already exists:
on the same chain the 20260828 gate (noisy-readout label) beats the 20260903 pf gate
1.2–1.3x at deep cuts (20260907 part 2), and at d5/p=0.005 its top logit level (47 % of
blocks) has per-block LER 3.46e-5 = the empty-bulk oracle 3.40e-5 at 26.6 %.  The
20260916 conditioned gates were fine-tuned from the pf gate on ro0 data, i.e. from the
worse chain arm.  Rejected alternatives: leave-one-out chain labels (a 0/1 draw of a
~1e-6 event, no information per sample); graded partial-gap labels (not chosen).

**No circuit change is needed for "noise at both ends".**  `20260824/build_circuit.py`
applies data X errors before every round including round 1, and detector layer 1 is the
layer `--drop-initial-layer` hides; with `p_readout = p` the final hidden layer R+1 gets
the same data-error layer.  The visible d−1 layers are therefore flanked by hidden
noisy data layers on both sides, like a chain block between two seams (the chain
stitches blocks with seam *data* errors, `chain_stitch.py`).

## Files

| file | what it is |
|---|---|
| `collect_labeled_ro.slurm` | `20260915/collect_labeled.slurm` with `--ro ${P}`, RUN_DIR 20260922, job name `collect_labeled_ro`; 308-task array, same cell table (header) |
| `train_film_mig.slurm` | `20260916/train_film_mig.slurm` with DATA_DIR / COLLECT_DIR / OUT_DIR under 20260922, INIT_CKPT → 20260828, job name `filmro`; merges any un-merged cell first, then `mixing-p-training/train_film.py --auto-resume` |

Nothing under `stratified_data/`, `mixing-p-training/`, `20260824/`, `20260915/`,
`20260916/` is modified.  The loader (`data_mixed.py`, regex `_ro(?P<ro>[0-9.]+)_`),
the merge (`ro{ro:g}` in the stem, `p_readout` in the summary) and the trainer carry
the readout rate through without any ro0 assumption (grepped 2026-09-22).

## Sizing (measured 2026-09-22, login node, one core, `p_readout = p`)

| cell | LER (ro = p) | LER (ro0, 20260915) | shots/s | shots → 1e6 wrong | core-h |
|---|---|---|---|---|---|
| d5 p0.025 | 5.87e-2 | 4.74e-2 | 211k | 1.7e7 | 0.02 |
| d5 p0.005 | 3.70e-4 | 3.05e-4 | 940k | 2.7e9 | 0.8 |
| d7 p0.01 | 6.74e-4 | 5.57e-4 | 193k | 1.5e9 | 2.1 |
| d7 p0.005 | 2.59e-5 | 2.39e-5 | 330k | 3.9e10 | 32 |
| d9 p0.01 | 1.26e-4 | 1.05e-4 | 88k | 7.9e9 | 25 |
| d9 p0.005 | 2.6e-6 (18 wrong) | 1.62e-6 | 153k | 3.8e11 | ~700 |

Every cell's LER is 1.1–1.6x the perfect-readout value, so the 20260915 task table
(K per cell, 23.5 h walls) is reused unchanged and every task is cheaper than there:
**~760 core-hours total**, d9/p0.005 = 200 tasks × ~3.5 h at the login rate.

## Smoke (2026-09-22, neural_qec; steps 1-2 CPU on the login node, step 3 ran on the login-node GPU -- future GPU smokes go through `srun --partition=mig`)

1. `collect_labeled.py --d 5 --p {0.025, 0.005} --ro {0.025, 0.005}`, two tasks each,
   2e4 correct / 2e3 wrong: LER 5.82e-2 / 5.97e-2 and 3.82e-4 / 3.77e-4 (sizing table:
   5.87e-2 / 3.70e-4), 188k and 800k shots/s.
2. `merge_labeled.py` → `d5_p0.025_q0.025_ro0.025_ID{1,2}.npz`, summary
   `p_readout = 0.025`, `ler_cell = 5.90e-2`.
3. `train_film.py --cond film|head --init-ckpt 20260828/d5_st_attn.pt --p-train 0.025,0.005
   --max-steps 5`: loads the base keys (54 / 8 conditioning tensors zero-init), empty-bulk
   logit at init **+2.0310 at p = 0.025** = the 20260828 gate's own bf16 chain logit
   (2.03125, measured on the 20260831 chain tally), val pass per cell runs, checkpoint +
   json written with `init_ckpt`, `data_dir`, `z_empty`.

Smoke outputs stayed in the session scratchpad; nothing was written to `$S/20260922`.

## Submit (user runs these) — two stages

```bash
S=/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation
mkdir -p $S/20260922/logs $S/20260922/collect $S/20260922/data_mixed $S/20260922/models_film
cd /home/hc3285/EA_partial_gap_estimation

# stage 1: collection (cpu partition, 308 tasks, ~760 core-h)
sbatch 20260922/collect_labeled_ro.slurm

# stage 2, after ALL 308 tasks are COMPLETED (the train slurm merges each cell itself):
for cond in film head; do
  DISTANCE=5 COND=$cond sbatch -J filmro_${cond}_d5                  20260922/train_film_mig.slurm
  DISTANCE=7 COND=$cond sbatch -J filmro_${cond}_d7 --time=36:00:00  20260922/train_film_mig.slurm
  DISTANCE=9 COND=$cond sbatch -J filmro_${cond}_d9 --time=72:00:00  20260922/train_film_mig.slurm
done
```

Walls and batch sizes are 20260916's (24 / 36 / 72 h on mig, 800 / 400 / 200 per
cell; 20260916 used 3.1 / 7.7 / 18 h per epoch × 3 epochs).  Check in the first
collection log: `p=0.025 ... --ro 0.025` is implied by the file name in `out=` and
`[collect] ... LER=5.8e-02` (not 4.7e-02).  Check in the first training log:
`init base from .../20260828/models_st_p025/...` and `empty-bulk logit at init:
p=0.025:+2.0310`.

## Output

- Collection: `$S/20260922/collect/d{d}_p{p}/task_{7000+idx}.npz`, logs
  `$S/20260922/logs/collect_labeled_ro_{idx}.txt`
- Merged shards: `$S/20260922/data_mixed/d{d}_p{p}_q{p}_ro{p}_ID{k}.npz` + `d{d}_p{p}_summary.json`
- Gates: `$S/20260922/models_film/d{d}_{film,head}.pt` (+ `.last.pt`, `.json`), logs
  `$S/20260922/logs/filmro_{cond}_d{d}.txt`

## Evaluation (not built yet)

The 20260919 evaluator needs three changes before it can score these gates:
its proof pins `init = 20260903 pf gate` (check 0) and a `_ro0_` cell (0d/1d), and
the isolated stream runs with `P_READOUT=0.0` — for these gates the isolated arm
should run at `P_READOUT=$P` (the label's own circuit), and the replay check must
regenerate the `ro = p` collection batches.  The chain arm (`MBQC/`) is unchanged
except for the checkpoint path and the proof's init pin.  Read-out = the same
`plot_*` scripts with the 20260831 (noisy-readout gate) tallies as the paired
baseline instead of 20260907/20260910.

### Submitted (2026-09-22)

Stage 1: **job 14280003** (array 1-308, cpu partition, `collect_labeled_ro`), submitted
2026-09-22 on the user's instruction ("go ahead, generate the data first").  Stage 2
(the six `filmro_*` training jobs) waits until every task is COMPLETED and is submitted
by hand with the lines above.

### Stage 1 verified + stage 2 submitted (2026-09-23)

Collection job 14280003: 308/308 COMPLETED, no error in any log, every cell exactly 1e7 correct
+ 1e6 wrong (d7/p0.005 and d9/p0.01 are +8 from `ceil(quota/K)`), `p_readout == q == p` in every
shard, 11 GB. Measured LER (ro = p): d5 5.86e-2 → 3.75e-4, d7 4.47e-2 → 2.79e-5, d9 3.47e-2 →
1.83e-6 (sizing table said 2.6e-6 at d9/p0.005); longest task 9.8 h.

**Visibility proof (bulk syndrome only, no initial / final layer), run before submitting:**
the shards hold the FULL record, `full_shape(d) = (d+1, d-1, d)` = every detector layer of the
R+1 = d+1 layer circuit (d5: `num_detectors` 120 = 6×4×5). The training loader
(`data_mixed._Shard.batch` → `_materialize_batch(drop_initial_layer=True, drop_final_layer=True,
pf_bulk=False)`) was run on a merged d5/p0.025 shard (merge to scratchpad): batch shape
(B, 1, 4, 4, 5) and **bitwise equal to `unpack(packed)[:, 1:-1]`**, i.e. layers 0 (hidden noisy
initial) and R (hidden noisy readout) removed; both dropped layers carry ~2 events per shot, so
they are removed, not merely empty. The 20260828 init checkpoint's own `train_args` carry
`drop_initial_layer=True, drop_final_layer=True, pf_bulk=False`, so init and fine-tune see the same
d−1 visible layers. The trainer writes the same three flags into the new checkpoints' `train_args`.

Stage 2 submitted 2026-09-23 (user: "ok go ahead"):

| job | name | wall |
|---|---|---|
| 14318793 | filmro_film_d5 | 24 h |
| 14318794 | filmro_film_d7 | 36 h |
| 14318795 | filmro_film_d9 | 72 h |
| 14318796 | filmro_head_d5 | 24 h |
| 14318797 | filmro_head_d7 | 36 h |
| 14318798 | filmro_head_d9 | 72 h |

First-log checks: `init base from .../20260828/models_st_p025/...` and
`empty-bulk logit at init: p=0.025:+2.0310`. Each job merges its own cells into
`$S/20260922/data_mixed` first (d5 and d7 jobs merge the same cells only per distance, no clash).

### Stage 2 DONE (checked 2026-09-25)

All six `filmro_*` jobs COMPLETED with exit 0, 3 epochs each (50M shots/epoch), best = epoch 3
in every run, checkpoints + `.last.pt` + `.json` in `$S/20260922/models_film/`. First-log checks
passed in all six: `init base from .../20260828/models_st_p025/d{d}_st_attn.pt` and
`empty-bulk logit at init: p=0.025:+2.0310` (d5; d7 +2.9271, d9 +4.0438 = the 20260828 gates'
own values).

| gate | elapsed | h/epoch | best val_loss (ep3) | 20260916 (ro0 label) | z_empty ep3, p=0.025 → 0.005 |
|---|---|---|---|---|---|
| d5 film | 3.2 h | 1.02 | 0.45662 | 0.39293 | +2.09 → +1.82 |
| d5 head | 3.0 h | 0.96 | 0.45664 | 0.39295 | +2.09 → +1.83 |
| d7 film | 7.9 h | 2.54 | 0.38315 | 0.32420 | +3.18 → +2.51 |
| d7 head | 7.7 h | 2.46 | 0.38320 | 0.32428 | +3.10 → +2.52 |
| d9 film | 18.4 h | 5.95 | 0.32417 | 0.27161 | +4.11 → +2.93 |
| d9 head | 18.0 h | 5.81 | 0.32427 | 0.27171 | +4.32 → +2.92 |

film ≈ head again (Δ ≤ 1e-4 in val loss, as in 20260916). Val loss is ~0.05-0.06 higher than
20260916 at every d, as expected for the noisier (ro = p) label; not a regression. Val loss
still falling slowly at epoch 3 (d9: 0.3254 → 0.3246 → 0.3242). Note the empty-bulk logit
now DECREASES toward low p (init had it increasing: +2.03 → +2.93 at d5), i.e. the fine-tune
lowers trust in the empty bulk at low p — the intended effect of the noisy-end-layer label.

Next: adapt the 20260919 evaluator (init pin → 20260828, `_ro0_` → `_ro{p}_`, isolated arm at
`P_READOUT=$P`, paired baseline = 20260831 tallies). Not built yet.

## MBQC chain evaluator for the 20260922 gates (built 2026-09-25, `MBQC/`)

The 20260919 part 3 (the 20260910 exact-acceptance 10d-round chain ladder, p = q =
p_readout = P, ten independently postselected bulk blocks, exact cuts 100/80/60/50/40/20 %
with the randomized tie-break, seeds 11 / 11-14) run with the 20260922 gates bound to the
chain rate.  Same driver, same block stream, seams, readout and tie-break uniforms, so every
cell is a **paired** comparison with two baselines that already exist on disk at the same
seeds: the pf gate (20260910) and the ro0-label conditioned gate of the same arm (20260919).
The second ratio isolates the label: same architecture, same conditioning, same data recipe,
only the hidden final layer of the label circuit (and the init gate with it) differs.

Only the chain arm is built; the isolated-block sweep (20260919 part 1) and the val-loss
table (part 2) are not adapted.

| file | what it is |
|---|---|
| `MBQC/chain_film.py` | `20260919/MBQC/chain_film.py` imported as a module (it already rebuilds an `st_attn_film` ckpt, binds it to P and writes the `film_*` metadata); this wrapper only rewrites the free-text `gate` note and adds a `label` field. CKPT from the env |
| `MBQC/smoke_chain_film.py` | the chain scorer proof with the pins moved: init = `20260828/models_st_p025/d{d}_st_attn.pt`, data_dir = `20260922/data_mixed`; check 3's isolated reference circuit at `p_readout = P` (the label's circuit; the readout-noise layer feeds detector layer R+1 only, which the gate never sees). New checks: **1f** the init ckpt's own `train_args` = bulk only (drop_initial + drop_final, no pf bulk); **2c** the val shard's name carries `_ro{P}_` |
| `MBQC/postselect_chain_film.slurm` | 20260919's with CKPT → `20260922/models_film`, run dir → `$S/20260922/MBQC`, proof + driver → `20260922/MBQC`, job-name prefix `mbqcro_` |
| `MBQC/postselect_chain_film_packed.slurm` | the nine sub-24 h cells of one arm in one 24 h job (same cell order and block budgets as 20260910 / 20260919) |
| `MBQC/plot_chain_ro_vs_pf.py` | 20260919's read-out with the eval dir moved and the ro0 baseline added: per-arm four-panel ε and per-block figures, `chain_gain_ro_vs_pf` (ratio to the pf gate), `chain_gain_ro_vs_ro0` (ratio to the 20260919 gate of the same arm), per-cell table with both ratios |

Nothing under `20260919/`, `20260831/`, `20260910/` or `mixing-p-training/` is modified.

### Sizing and cost

Per arm exactly the 20260919 plan: one packed 24 h job (nine cells; 20260919's packed jobs
ran them in ~14 h), d7/p=0.005 and d9/p=0.01 at 24 h each, four d9/p=0.005 seeds at 48 h
each — **7 jobs, ~264 mig-hours per arm**, 14 jobs and ~528 mig-hours for both.  film ≡ head
in val loss again (Δ ≤ 1e-4), so if the budget must shrink, run the `film` arm only, or drop
the head arm's four d9/p=0.005 seeds first (192 of its 264 mig-hours).

### Submit (user runs these)

```bash
S=/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation
mkdir -p $S/20260922/MBQC/logs $S/20260922/MBQC/eval
cd /home/hc3285/EA_partial_gap_estimation
L=20260922/MBQC/postselect_chain_film.slurm

for c in film head; do
  COND=$c sbatch -J mbqcro_${c}_packed 20260922/MBQC/postselect_chain_film_packed.slurm
  DISTANCE=7 COND=$c P=0.005            sbatch -J mbqcro_${c}_d7_p005 --time=24:00:00 $L
  DISTANCE=9 COND=$c P=0.01  BATCH=4096 sbatch -J mbqcro_${c}_d9_p01  --time=24:00:00 $L
  for s in 11 12 13 14; do
    DISTANCE=9 COND=$c P=0.005 SEED=$s BATCH=4096 sbatch -J mbqcro_${c}_d9_p005_s$s --time=48:00:00 $L
  done
done
```

First things to check in `$S/20260922/MBQC/logs/mbqcro_film_packed.txt`: `cond=film ...
accs=1.0,0.8,0.6,0.5,0.4,0.2 tie_break=1`, `ckpt=.../20260922/models_film/d5_film.pt`, both
proofs `ALL CHECKS PASSED` (the scorer proof's 1b line must name `20260828/models_st_p025`),
`bound to p=0.025`, and the d5/p=0.025 summary's `acc.meas` on nominal.

### Output and read-out

- Tallies: `$S/20260922/MBQC/eval/d{d}_{film,head}_chain_p{025,02,01,005}_s{seed}.npz`
  (20260831 schema + `tie_frac`; metadata carries the `film_*` fields with
  `film_init_ckpt` = 20260828 and `film_train_data_dir` = 20260922/data_mixed, plus `label`)
- Logs: `$S/20260922/MBQC/logs/mbqcro_*.txt`
- `python 20260922/MBQC/plot_chain_ro_vs_pf.py` → `MBQC/chain_eps_per_round_vs_d_{film,head}`,
  `MBQC/chain_per_block_ler_vs_d_{film,head}`, `MBQC/chain_gain_ro_vs_pf`, `MBQC/chain_gain_ro_vs_ro0`
  (png + pdf) and the per-cell table on stdout.  Set `PARTIAL` for tallies read off a running job.

The 20260910 and 20260919 tallies are read, never written.

What to read out of `chain_gain_ro_vs_ro0`: the 20260919 read-out found the conditioned
ro0 gates 0.95-1.0 of the pf gate at p ≥ 0.02 and 0.86-0.89 at d9/p=0.01 at light cuts,
and the chain/isolated per-block ratio the same for every gate (the extra chain failures
are in what the gate cannot see).  If the ro = p label does what it was built for, the
ratio to the same-arm ro0 gate should fall below 1 at the deep cuts (20-40 %), where the
ro0 gates' top logit level is the empty visible bulk and the blocks they wrongly trust
fail only in the chain; ~1 everywhere would mean the hidden noisy final layer does not
re-rank the visible volume either.

### Verified before submitting (2026-09-25, `srun --partition=mig`, neural_qec)

Scorer proof at three cells, all `ALL CHECKS PASSED`:

| cell | arm | 1b init | 2b logit identity | 3 KS (bulk vs isolated at ro = P) vs floor | 4 λ scale | 4b |z(P) − z(p_ref)| |
|---|---|---|---|---|---|---|
| d5 / p=0.005 | film | 20260828 | max\|dz\| = 0 over 20,000 shots of `d5_..._ro0.005_ID11` | 0.0093 vs 0.0082 | 1.4449 | 3.37 |
| d7 / p=0.025 | head | 20260828 | 0 over 20,000 shots of `d7_..._ro0.025_ID11` | 0.0060 vs 0.0047 | 1.0000 | identical (= p_ref) |
| d9 / p=0.01 | film | 20260828 | 0 over 20,000 shots of `d9_..._ro0.01_ID11` | 0.0072 vs 0.0107 | 1.2543 | 4.26 |

1f (init ckpt's own train_args = bulk only) and 2c (val shard named `_ro{P}_`) pass at all
three.  **Negative control**: the 20260916 d5 film checkpoint as `CKPT` → FAIL at 1b (init =
20260903 pf gate) and 1c (data_dir = 20260915), exit 1 before any replay, so the slurm's
`set -e` would abort the job.  Stitch identity proof (d5, p=0.005, 1e5) PASSED.

Driver smoke d5 / p=0.005 / film, seed 11, N_CAL 5e4, 1e6 blocks: 62 s on the MIG slice
(16.2k blocks/s), exact cuts land on nominal to ±0.003, τ for 60/50/40/20 % = +1.60 /
+1.76 / +1.80 / +1.83 (the ro = p gate's top logit levels are NOT one plateau here: the ro0
film gate had τ = +2.31 shared by 40 % and 20 %).  Run twice (node-local /tmp, then scratch):
bitwise the same table (388 / 51 / 18 / 15 / 17 / 6 wrong).  Tally metadata carries
`film_init_ckpt` = 20260828, `film_train_data_dir` = 20260922/data_mixed, `tie_break: true`,
the `gate` note and the new `label` field.  `plot_chain_ro_vs_pf.py` with `FILM_CE` at the
smoke tally read all three tag families (pf, film0/head0, film), wrote the film figures and
both gain figures, and printed both ratios (6-51 kept-wrong per cut: a read-out check, not
a result).  Smoke tally and test figures deleted; nothing is left under `$S/20260922/MBQC`.

### Submitted (2026-09-25, user: "go ahead")

All 14 jobs on `mig`, seed 11 (d9/p=0.005 seeds 11-14), tallies to `$S/20260922/MBQC/eval/`,
logs to `$S/20260922/MBQC/logs/mbqcro_*.txt`:

| arm | packed (nine cells) | d7 p=0.005 | d9 p=0.01 | d9 p=0.005 s11-14 |
|---|---|---|---|---|
| film | 14439651 | 14439652 | 14439653 | 14439654-57 |
| head | 14439658 | 14439659 | 14439660 | 14439661-64 |

Expected: packed ~14 h after start, the 24 h cells at the wall, the seeds at the 48 h wall.
First thing to check in `mbqcro_film_packed.txt`: `ckpt=.../20260922/models_film/d5_film.pt`,
both proofs `ALL CHECKS PASSED` with 1b naming `20260828/models_st_p025`, `bound to p=0.025`.
