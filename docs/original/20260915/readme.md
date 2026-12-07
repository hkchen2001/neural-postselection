# 20260915 — code-capacity overlays + empty-bulk oracle cut on the MBQC chain

## Part 1 — figures: chain per-block LER vs d with the 2D code-capacity floor

| file | what |
|---|---|
| `chain_per_block_ler_vs_d_codecap_20260910.{png,pdf}` | `20260910/MBQC/chain_per_block_ler_vs_d` (exact acceptance, cuts 80/60/50/40/20 %) plus the code-capacity LER of the same unrotated code in red dash-dot in every panel |
| `chain_per_block_ler_vs_d_codecap_20260907.{png,pdf}` | the same for `20260907/MBQC/chain_per_block_ler_vs_d` (quantile-calibrated run, cuts 80/60/40/20 %, hollow chain markers where the cut missed nominal) |
| `ler_vs_d_pfgate_codecap.{png,pdf}` | `20260907/ler_vs_d_pfgate` (ISOLATED R = d block, perfect readout, ro = 0 gate, cuts 99–20 %) plus the same red code-capacity curve; added 2026-09-15 evening |
| `plot_ler_vs_d_pfgate_codecap.py` | the 20260907 plot script verbatim + the red curve; prints the 20 % cut / code-capacity ratio per cell |
| `plot_chain_per_block_vs_d_codecap.py` | the 20260910 plot script verbatim + the red curve; `RUN=20260910` (default) or `RUN=20260907` |
| `cc_data.py` | loads the code-capacity tallies (`code-capacity-benchmark/test`), the d = 9 / p = 0.005 extrapolation rule, the curve drawer |

Code-capacity numbers, sampler and self-test: `code-capacity-benchmark/`
(readme there).  The d = 9 / p = 0.005 code-capacity point is extrapolated
(hollow, `extrap.`): 4.3e-8 from Λ_79(0.01) · 2; the partial measurement
(14 wrong / 4.13e8) gives 3.4e-8 ± 27 %.  Neither original figure was modified.

Regenerate (quantum_env):

    cd 20260915 && RUN=20260910 python plot_chain_per_block_vs_d_codecap.py
    cd 20260915 && RUN=20260907 python plot_chain_per_block_vs_d_codecap.py
    cd 20260915 && python plot_ler_vs_d_pfgate_codecap.py

### Reading

Per-block chain LER over the code-capacity LER:

| p | d | no postsel. | 20 % cut |
|---|---|---|---|
| 0.025 | 5 / 7 / 9 | 12.5 / 43.7 / 181 | 2.6 / 6.5 / 22.9 |
| 0.02 | 5 / 7 / 9 | 14.5 / 47.7 / 184 | 2.3 / 4.6 / 12.3 |
| 0.01 | 5 / 7 / 9 | 13.8 / 33.7 / 81 | 1.6 / 2.4 / 3.1 |
| 0.005 | 5 / 7 / 9 | 12.9 / 25.0 / 44* | 1.9 / 2.0 / 2.4* |

The ISOLATED R = d block with perfect readout (20260907/ler_vs_d_pfgate,
one hidden round; overlay `ler_vs_d_pfgate_codecap`) at the 20 % cut over
code capacity:

| p | d = 5 / 7 / 9 |
|---|---|
| 0.025 | 1.62 / 3.09 / 8.14 |
| 0.02 | 1.36 / 2.12 / 4.24 |
| 0.01 | 1.13 / 1.10 / 1.71 |
| 0.005 | 1.14 / 1.20 / 1.14* |

i.e. 1.1–1.2x at p = 0.005 — the one-hidden-round floor.  The chain (1.1 hidden rounds per
block: nine seams, the first round, the readout) sits at ~2x.  Part 2 asks
where the extra unit comes from.

## Part 2 — sanity check: postselect on an EMPTY visible bulk (d = 5, p = 0.005)

### Task

Replace the gate by the oracle rule "keep the block iff its visible volume
(the d − 1 layers the gate sees) contains no detector event", on the same
chain, same stitching, same decoder as 20260910.  Measure the per-block LER
of the kept chains and compare with

- the 2D code-capacity LER at d = 5, p = 0.005: **2.75e-5** (± 6 %),
- the hidden-round floor 1.1 × that = **3.0e-5**,
- the gate's 20 % cut in 20260910: **5.1e-5** (1.9x code capacity).

If the empty-bulk cut lands at ~3.0e-5, the gate's excess is leak plus
configurations with a small visible footprint; if it lands at ~5e-5, the extra
unit is structural (the decoder fails hidden-round chains more often than 2D).

### Code

`20260831/MBQC/postselect_chain.py` gains `SCORER=count` (2026-09-15; default
`nn`, bitwise the old program): z = −(number of visible detector events), no
model loaded.  With `TAUS=0` the keep rule `z >= 0` selects exactly the empty
blocks.  The tally gains `cal_count_hist` (histogram of visible-event counts
over the calibration blocks); `metadata_json` carries `scorer` and
`checkpoint = "none (SCORER=count)"`.

### Smoke (2026-09-15, login node CPU, neural_qec)

`SCORER=count DISTANCE=5 P=0.005 SEED=21 N_CAL=5e4 N_BLOCKS_TOTAL=3e6 ACCS=1.0,0.27 TAUS=0,0`:

| cut | acc. measured | chains | wrong | chain LER | per-block LER |
|---|---|---|---|---|---|
| none | 1.0000 | 300,000 | 1,032 | 3.44e-3 | 3.45e-4 (20260910: 3.56e-4) |
| empty bulk | 0.2662 | 79,850 | 23 | 2.88e-4 | **2.9e-5 ± 21 %** |

Empty fraction 0.2662 vs the prediction (1 − p)^(4·41 + 5·20) = 0.266.
Throughput 100k blocks/s, decode 218k chains/s (6 % of wall) on one login core.
The 23-event number already points at the floor (1.05 ± 0.22 x code capacity),
which is what the array is sized to settle.

### SLURM — `postselect_chain_empty.slurm`

Array of 4 tasks (seeds 21–24), each 2.5e8 blocks, mig, 1 core, 8 GB, 3 h
(measured rate gives ~45 min on a login core; mig is 2–3x slower).  Expected
per seed: 6.7e6 empty chains, ~1,900 wrong; pooled ~7,700 wrong → ± 1.1 %.
Runs the stitch identity proof, then the driver; tally written every 5 min and
5 min before the wall.

    sbatch 20260915/postselect_chain_empty.slurm

**Submitted 2026-09-15: job 13952625 (array tasks 1-4, seeds 21-24), all pending at submit.**

### Output

- Tallies: `/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260915/eval/d5_chain_p005_s{21,22,23,24}.npz`,
  20260831 schema (`acceptance_grid` = [1.0, 0.27] labels, `tau` = [−inf, 0],
  `n_blocks_seen`, `n_accepted`, `n_chains`, `n_wrong`, `cal_logits_hist`,
  `cal_count_hist`, `metadata_json`).  Pool seeds by summing the count arrays.
- Logs: `/scratch/gpfs/SARANGG/hc3285/EA_partial_gap_estimation/20260915/logs/mbqc_empty_d5_p005_{1..4}.txt`
- per-block LER = 1 − (1 − n_wrong/n_chains)^(1/10).

### Part 2b — the same oracle on the ISOLATED perfect-readout block (d = 5, p = 0.005)

Every chain block above is charged one unpostselected seam round, so the chain's
1.24x is "seam + block residual".  This arm measures the block residual alone:
the 20260907 circuit (R = d + perfect readout, p = q, p_readout = 0, MWPM label)
streamed through `20260828/postselect_stream_lowp.stream_batches` — byte-identical
circuit and visible volume (initial + final layer dropped) to the ro = 0 gate
sweep — keeping a shot iff its visible volume is empty.  Compare with the gate's
20 % cut on the same block: **3.1e-5 = 1.14x code capacity** (20260907), and with
the code-capacity LER 2.75e-5.

Why it is not a foregone conclusion: the gate does NOT rank the empty bulk on
top.  Scored in fp32 on CPU, the all-zero d = 5 volume gets logit +2.638, while
~27 % of natural blocks at p = 0.005 score strictly above it (up to +2.659,
including blocks with 2, 4, 6 visible events); the top level is a ~0.02-wide
plateau holding ~63 % of blocks.  The 20260910 thresholds at 60/50/40/20 % all
sit at bf16 2.640625 = the empty bulk's own rounded logit, so the 20 % kept set
is "blocks the gate rates above empty" plus a random slice of the plateau.

| file | what |
|---|---|
| `postselect_block_empty.py` | the driver: stream, count visible events, keep iff 0, tally (`n_total, n_wrong, n_kept, n_kept_wrong, count_hist, metadata_json`), atomic save every 5 min |
| `postselect_block_empty.slurm` | array 1-4 (seeds 31-34), 1e8 shots each, mig 1 core 2 h |
| `gate_top_composition.py` | Part 2c: empty fraction of the kept set at each chain cut, cuda bf16, TIE_BREAK rule (run via mig srun, no artifact) |

Smoke (login, 2e5 shots): 39k shots/s, empty fraction 0.2660 (predicted 0.266),
no-cut LER 3.6e-4, 0 wrong in 53k kept.  Expected pooled: ~1.06e8 kept blocks;
at 0.24x code capacity that is ~700 wrong (± 4 %).

    sbatch 20260915/postselect_block_empty.slurm

**Submitted 2026-09-16: job 13969651 failed at once (conda activate under `set -u`; prologue fixed to the chain script's), resubmitted as job 13969691 (array 1-4).**
Tallies: `$S/20260915/eval/d5_block_p005_empty_s{31..34}.npz`; logs
`$S/20260915/logs/block_empty_d5_p005_{1..4}.txt`.  Pool by summing.

### Result (2026-09-16, all four tasks done, 96 s each on mig — 1.0e6 shots/s)

Pooled 4e8 shots, no-cut LER 3.05e-4 (11.1x code capacity); empty fraction 0.2664.

| block (isolated, perfect readout), d = 5, p = 0.005 | kept | wrong | LER | / code cap |
|---|---|---|---|---|
| empty-bulk oracle (acc 26.6 %) | 1.066e8 | 3,311 | **3.107e-5 ± 1.7 %** | **1.13x** |
| gate, 20 % cut (20260907) | | | 3.13e-5 | 1.14x |
| gate, threshold grid 2.60 / 2.55 / 2.50 (acc 62 / 66 / 70 %) | | | 3.08 / 3.11 / 3.19e-5 | 1.12 / 1.13 / 1.16x |
| gate, threshold 2.30 (acc 76 %) | | | 3.39e-5 | 1.23x |

So on the isolated block the gate's whole top plateau (acceptance 15–62 %) sits
at the empty-bulk value, 1.12–1.14x: gate = oracle = the one-hidden-round floor
(the block's FIRST data round, e_1, is what the visible volume never sees).  The
gate does not need to find the empty blocks here; with perfect prep and perfect
readout on both ends everything it rates near the top is as good as empty.

The chain (20260910, same gate, same p, per block):

| chain cut | tau (bf16) | per-block LER | / code cap |
|---|---|---|---|
| 80 % | 2.172 | 6.26e-5 | 2.27x |
| 60 / 50 / 40 % | 2.625 / 2.641 / 2.641 | 4.73 / 4.71 / 4.74e-5 | 1.72x |
| 20 % | 2.641 | 5.10e-5 | 1.86x |
| empty-bulk oracle (26.6 %) | — | 3.40e-5 | 1.24x |

The Part 2 sentence "the chain's 1.24x is seam + block residual with the residual
~0.24x" was an inference and is WRONG: the block residual behind an empty bulk is
1.13x on its own.  Both setups hide exactly one data round per block from the gate
(isolated: e_1; chain: the seam), and the oracle lands at that floor in both,
1.13x vs 1.24x.  What changes is the gate's plateau: flat at the floor in
isolation, 1.7–1.9x in the chain, and WORST at the 20 % cut, i.e. the blocks the
gate ranks strictly above the empty bulk are the ones that fail most in the chain.
The isolated block has perfect boundaries at both ends and a noisy seam at
neither; the non-empty plateau blocks (single edge events, measurement-error-like
pairs) are resolved for free by the perfect readout and are not by a seam.
The gate, trained on the perfect-readout block, has no signal that those matter.

### Part 2c — does the 20 % cut pick empty bulks?  (2026-09-16, `gate_top_composition.py`, mig srun 13969925)

2e6 blocks from the chain sampler (seed 11), scored exactly as the chain driver
scores them (cuda bf16), the chain's TIE_BREAK rule at each A.  The empty bulk
scores bf16 **+2.640625**; the level above it, **+2.656250**, holds 15.3 % of
all blocks and contains **no empty block**.

| A | tau (bf16) | P(z > tau) | P(z = tau) | keep-at-tau | empty fraction of kept set |
|---|---|---|---|---|---|
| 80 % | +2.156 | 0.800 | 0.007 | 0.07 | 0.33 |
| 60 % | +2.609 | 0.599 | 0.021 | 0.04 | 0.44 |
| 50 % | +2.641 | 0.153 | 0.409 | 0.85 | 0.45 |
| 40 % | +2.641 | 0.153 | 0.409 | 0.60 | 0.40 |
| **20 %** | +2.641 | 0.153 | 0.409 | 0.11 | **0.15** |

Base rate 0.266.  So no: at 20 % the postselector ANTI-selects the empty bulk.
The kept set is the whole top level (15.3 % of blocks, zero empties) plus an
11 % random slice of the empty bulk's own level (which is 65 % empty).  The top
level is 71 % two-event blocks, 19 % four-event, 4 % one-event, 3 % three-event
(composition by count in the script output).  Empty blocks are enriched only
at the 40–60 % cuts (40–45 %), which is why the chain LER is flat at 1.72x
there and rises to 1.86x at 20 %, while the oracle sits at 1.24x.

Open: measure the chain per-block LER of the top level alone (z = +2.65625,
all non-empty) to pin the excess on those two-/four-event blocks directly.

## Environment

    module load anaconda3/2025.6 && conda activate neural_qec   # driver (stim 1.16, pymatching 2.4, torch 2.12)
    module load anaconda3/2024.10 && conda activate quantum_env # plots, code_capacity.py

## Part 3 — label-stratified streaming collection at five rates (mixed-p training data)

### Task

For every cell d ∈ {5, 7, 9} × p ∈ {0.025, 0.02, 0.015, 0.01, 0.005} (q = p,
**perfect readout**, R = d block — byte-identical to the circuit that generated
the 20260902 training set and to the block the 20260910 chain is built from;
verified for d = 5, 7, 9 on 2026-09-15), stream fresh shots and keep
**1e7 correct + 1e6 wrong**.  Wrong shots are kept in full until the quota;
correct shots are a uniform reservoir (algorithm R) over all correct shots
seen, so retention depends on the label only and the per-label retention
probability is stored per shot (`retain_prob`; weight 1/retain_prob to recover
the natural class mix at that p).  Purpose: a mixed-p training set that shows
the gate low-score and high-score syndromes together, with the low-p wrong
shots that natural sampling almost never produces.

### Code

| file | what |
|---|---|
| `stratified_data/collect_labeled.py` | one task: stim sampler + MWPM labels, label reservoirs, full-stream + per-bin counters, atomic saves every 15 min, `--time-limit` |
| `stratified_data/merge_labeled.py` | pools a cell's `task_*.npz` into shuffled 1e6-shot shards in the 20260824 loader format (+ `p, count, bin_id, retain_prob, task_seed, batch_id, shot_index`) and a `*_summary.json` |
| `stratified_data/bins.py` | visible-bulk transform + detector-count bins (audit counters) |
| `collect_labeled.slurm` | 308-task array (cell table in the header), cpu partition, 1 core / 4 GB / 23.5 h |

### Smoke (2026-09-15, login node)

- Array-index → cell mapping checked at every cell boundary (1, 4, 5, 17, 24, …, 308; 309 rejected).
- d5 p0.025, two tasks to a 2e4/2e3 quota: LER 4.68e-2 / 4.97e-2, 2.2e5 shots/s; merge → 2 shards; the existing loader reads them (8,1,4,4,5).
- d9 p0.005, 60 s: **1.44e5 shots/s, LER 2.18e-6** (19 wrong in 8.7e6), partial file saved at the time limit.

### Sizing (from the smoke rates)

| cell | K tasks | shots to 1e6 wrong | core-h | per task |
|---|---|---|---|---|
| d5 p≥0.01 | 4 each | ≤ 3.6e8 | ≤ 0.5 | minutes |
| d5 p0.005 | 8 | 3.3e9 | ~4 | 0.5 h |
| d7 p0.01 | 8 | 1.9e9 | ~3 | 0.4 h |
| d7 p0.005 | 24 | 4.2e10 | ~60 | 2.5 h |
| d9 p0.01 | 24 | 8e9 | ~25 | 1 h |
| d9 p0.005 | 200 | **4.6e11** | **~880** | ~4.4 h (login rate) |

Total ≈ 1,000 core-hours of the 9,600 budget; the wall (23.5 h) is 5x the
expected d9/p0.005 task time, so a 2x slower node still finishes.

### Submit (user confirms first)

    sbatch 20260915/collect_labeled.slurm

**Submitted 2026-09-15: job 13956112 (array 1-308).**

Then, per cell:

    python stratified_data/merge_labeled.py --cell-dir $S/20260915/collect/d{d}_p{p} --out-dir $S/20260915/data_mixed

### Output

- Per task: `$S/20260915/collect/d{d}_p{p}/task_{seed}.npz` (seed = 7000 + array index).
- Merged: `$S/20260915/data_mixed/d{d}_p{p}_q{p}_ro0_ID{k}.npz`, 11 shards per cell, + `d{d}_p{p}_summary.json`.
- Logs: `$S/20260915/logs/collect_labeled_{task}.txt`.
