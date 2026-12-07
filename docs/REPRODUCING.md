# Reproducing the experiments

The scope is the models actually used in the paper figures, together with their
simulation, dataset generation, training, evaluation, and plotting code. Original
training datasets and intermediate optimizer checkpoints are not distributed.
Two workflows are supported: use a supplied final checkpoint to evaluate fresh
samples, or generate data and train the corresponding model before evaluation.
Saved evaluation results are also supplied for replotting without Monte Carlo.

## Environment and a small integration run

Use Python 3.11 and install the runtime dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-runtime.txt
python scripts/verify_bundle.py
python scripts/smoke_pipeline.py --output outputs/smoke
python scripts/check_pretrained.py
python scripts/plot_saved_panels.py
```

The smoke run generates small independent datasets and exercises the Bell
reference decoder, its label-generation step, the single-round Bell postselector,
the d-round Bell postselector, both MBQC single-rate readout settings, and both
FiLM training settings. It uses the original model architectures, small batches,
and brief CPU training. Its output weights are **test artifacts, not the paper's
trained models**. It does not establish convergence or reproduce the reported
error rates. `check_pretrained.py` checks all 29 supplied weights
on fresh simulated inputs, including the Bell reference-decoder labeling path.
For postselection, the first and last hidden detector layers are withheld in the MBQC network inputs; Bell postselectors do not receive the final
readout layer.

## Model families and training routes

Paths in this table are relative to `code/research/`. All generator/trainer entry
points accept `--help`. Date directories preserve the original import structure.

| Final model family | Data generation / labels | Training | Paper use |
|---|---|---|---|
| Single-round Bell, p=q=0.1 | `logical_bell_stim/offline/generate_offline_data.py`, then `online/generate_online_data.py` under the same Bell directory | `logical_bell_stim/offline/train.py` for the reference decoder; `logical_bell_stim/online/train.py` for the postselector | Figs. 3(d), 4(b,c) |
| Single-round Bell, p=0.1, q=0.01 | Same generator and relabeling route; reference input is `even1ro` | Same trainers, with the q=0.01 production configuration | Fig. 3(c) |
| d-round Bell, p=q=p_data=0.025 | `logical_bell_stim/bell3d/generate_online_data.py` (Stim + MWPM labels) | `logical_bell_stim/bell3d/train.py`, historical `raw` input representation | Fig. 4(b) |
| Single-rate MBQC, noisy readout | `20260824/gen_dataset.py`, p=q=p_readout=0.025 | `20260824/train_attn.py`, `st_attn`, balanced BCE, both boundary layers dropped | Fig. 5 baseline; initialization of noisy-readout FiLM |
| Single-rate MBQC, perfect readout | Same generator, p=q=0.025, p_readout=0 | Same trainer/configuration | Fig. 7; initialization of perfect-readout FiLM |
| Mixed-rate FiLM, noisy readout | `stratified_data/collect_labeled.py` with `--ro p`, then `merge_labeled.py` | `mixing-p-training/train_film.py`, initialized from the noisy-readout single-rate model | Figs. 1, 2, 5, 6, 8 |
| Mixed-rate FiLM, perfect readout | Same collection/merge route, `--ro 0` | Same FiLM trainer, initialized from the perfect-readout single-rate model | Fig. 8 comparison |

The reference decoders determine the correctness labels for Bell supervision and
fresh Bell evaluation. They are not intermediate epochs of the postselectors.
If an existing dataset already contains those correctness labels, training the
postselector can consume it directly. For the MBQC and d-round Bell routes,
correctness labels are computed with MWPM and require no neural reference decoder.

The unused `head` and Bell `bal05` models in the original result archive are not
part of the released final-model inventory. There is one supplied checkpoint
per required family and code distance, including the explicitly marked d=9
d-round epoch-6 alternative; training-epoch histories are excluded.

## Training configurations

The original job configurations are retained in `configs/original/`, with personal
email notification directives removed.
They document production settings; their SLURM partitions and cluster paths are
not portable launch commands. Corresponding original experiment notes are in
`docs/original/`.

- Single-round Bell: `20260630/train_offline_mig.slurm` and
  `20260703/train_online_mig.slurm`; depth d+1, 128 channels, two 256-unit
  normalized head layers, plain cross-entropy/BCE. For the q=0.01 distribution,
  use `20260712/train_offline_even1ro_mig.slurm` and
  `20260715/train_online_mig.slurm`.
- d-round Bell: `20260718/train_bell3d_mig.slurm` and
  `20260718/train_bell3d_a100.slurm`. Preserve the historical raw input format.
  The saved figure evaluations identify epoch 10 for d=5,7 and epoch 4 for d=9.
- Single-rate MBQC: `20260824/train_attn_mig.slurm` with `ARCH=st_attn`, four
  epochs, six attention heads, head width 192, learning rate 3e-4, weight decay
  1e-4, and balanced BCE. Use p_readout=0.025 or 0 according to the family.
- FiLM: `20260916/train_film_mig.slurm` (perfect readout) and
  `20260922/train_film_mig.slurm` (noisy readout). The five training rates are
  0.025, 0.02, 0.015, 0.01, 0.005; three epochs; learning rate 1e-4 with cosine
  decay to 1e-5. The single-rate checkpoint is the initialization, not an
  unrelated extra model. Collection scripts record the correct/wrong quotas
  and per-distance batch sizes.

Generate at least two shards for a file-level training/validation split. Keep
reference-decoder training, postselector training, validation, and final test
cohorts appropriately separate. For an already generated dataset, pass its glob
to the corresponding trainer; generation is not required again.

## Example: generate and train a single-rate MBQC model

Run from the repository root. This small example checks the workflow; increase
the sample count and use the recorded production configuration for a scientific
training run. The perfect-readout variant changes `--p-readout` to `0.0` and uses
separate data and output directories.

```bash
python code/research/20260824/gen_dataset.py outputs/data/noisy \
  --distances 5 --shots 1024 --shots-per-part 256 --workers 1 \
  -p 0.025 -q 0.025 --p-readout 0.025
python code/research/20260824/train_attn.py 'outputs/data/noisy/*.npz' \
  --output outputs/models/noisy_d5.pt --arch st_attn \
  --n-heads 6 --head-hidden 192 --epochs 4 --batch-size 16 \
  --balanced-bce --drop-initial-layer --drop-final-layer \
  --device cpu --amp off --num-workers 0
```

For FiLM, collect each of the five noise-rate cells with
`stratified_data/collect_labeled.py`, merge each cell with `merge_labeled.py`, and
pass the resulting directory and the matching single-rate checkpoint to
`mixing-p-training/train_film.py --data-dir ... --init-ckpt ... --cond film`.
The smoke utility contains a runnable small example of both readout settings.
Production collection quotas are in the retained collection SLURM files.

## Example: fresh Bell evaluation and signed logits

This entry point uses the supplied postselector and matching reference decoder.
It generates fresh samples, labels them, and writes logits, correctness labels,
signed logits, and threshold counts. It does not require a `bal05` checkpoint
or an original training dataset.

```bash
python scripts/evaluate_bell.py --family q001 --distance 5 \
  --shots 1024 --output outputs/bell_q001_d5.npz
python scripts/evaluate_bell.py --family single-round --distance 5 \
  --p 0.02 --shots 1024 --output outputs/bell_p002_d5.npz
```

`q001` defaults to p=0.1, q=0.01 and supports d=5,7,9. `single-round`
loads the p=q=0.1-trained model, defaults to q=p, and supports d=5,7,9,11.
Set `--q` explicitly to change the measurement error rate. These small examples
check the workflow; they are not sufficiently large for low-LER estimates.
The output refuses to overwrite an existing file. Source functions and the
original visible-input transform are reused without changing the model.

## Example: evaluate a supplied final FiLM model

This small run demonstrates loading a real supplied checkpoint and evaluating
newly simulated postselected memories. Increase both calibration and evaluation
budgets for meaningful LER statistics; the small test is not a figure estimate.

```bash
DISTANCE=5 P=0.025 CKPT="$PWD/models/mbqc_noisy_readout_film/d5.pt" \
  OUT="$PWD/outputs/film_d5_test.npz" N_CAL=32 N_BLOCKS_TOTAL=100 \
  BATCH=8 CHAIN_BATCH=10 ACCS=1.0,0.5 TIE_BREAK=1 MAX_CHAINS=10 \
  python code/research/20260922/MBQC/chain_film.py
```

The other final-model evaluation entry points are:

| Task | Entry point | Required inputs / configuration |
|---|---|---|
| Single-round Bell threshold sweep | `20260704/postselect_online.py` | `DISTANCE`, `CKPT`, `DATA_GLOB` with correctness-labeled test shards, `OUTPUT`, `EVAL_FILES=all` |
| d-round Bell streaming sweep | `20260718/postselect_bell3d_stream.py` | `DISTANCE`, `P=0.025`, `CKPT`, `SHOTS`, `OUTPUT`, `DUMP_SHOTS=0`, `DUMP_PATH` |
| Pooled teleportation | `20260720/run_pooled_teleport.py` | `DISTANCE`, `P`, `CKPT`, `OUT_DIR`, `OUTPUT`, `RESP_CACHE`, `SHOTS_MIN`, `SHOTS_MAX`, `CAL_PATTERNS`, `TARGETS`, `GATES`; Fig. 3(d) uses `P=0.01`, `N_TELEPORT=d` |
| Single-rate MBQC isolated block | `20260828/postselect_stream_lowp.py` | `DISTANCE`, `P`, `P_READOUT`, `CKPT`, `SHOTS`, `OUT_DIR`, `OUTPUT` |
| Single-rate MBQC memory | `20260831/MBQC/postselect_chain.py` | Same memory environment as the example; use the single-rate checkpoint |
| Perfect-readout FiLM memory | `20260919/MBQC/chain_film.py` | Same memory environment; use the perfect-readout-trained FiLM checkpoint |
| String splitting | `20260831/MBQC/postselect_chain.py` | `SCORER=pg`, `PG_METHOD=recursive_shadow_estimation`, `PG_MAX_DEPTH=3`; no neural checkpoint |

These paths are relative to `code/research/`. Set all output paths explicitly;
historical scratch-directory defaults in evaluation scripts are retained only
as provenance. The main memory driver is the version recovered from the paper's
production bundle, including the string-splitting branch.

## Input, output, and source paths

Run the documented commands from the repository root. Source imports are resolved
relative to the installed script locations under `code/research/`; no original
project checkout is required. Use the supplied paths under `models/` for checkpoint
inputs and `outputs/` for generated datasets, new checkpoints, and evaluation files.
Relative command-line paths are resolved from the working directory.

Historical cluster paths in `configs/original/`, `code/production_snapshots/`,
and original plotting scripts are records of the production environment, not
portable defaults. Environment-configured evaluators may also retain these defaults:
set the input/output variables listed above explicitly. Saved checkpoint metadata
can contain original training paths; loading the released weights does not read
those paths. Use `scripts/plot_saved_panels.py` for portable figure rendering.
Environment-configured research entry points accept `--help` without starting a run.

## Replotting and current limitations

`python scripts/plot_saved_panels.py` reads only `data/figure_tables/` and writes
PDF/PNG outputs under `outputs/figures/`. It reuses the original renderer logic,
error bars, histogram display arrays, and recorded d-round gains. It produces
quantitative panels for Figs. 1--4 and full numerical Figs. 5--8. Schematics and
accepted full figure PDFs are supplied separately. The latest manual composite
layouts are not yet reproduced by this command.

`python scripts/audit_figure_models.py` traces the checkpoint paths recorded in
the saved evaluation files. The evidence is in
`provenance/figure_model_evidence.json`, with example result members and observed
epochs. The bundle supplies all model families. There is one version exception:
`models/bell_d_round/d9_epoch6.pt` is epoch 6, whereas Fig. 4(b) was evaluated
with epoch 4. Use the explicit epoch-6 filename only for new evaluations; it
cannot regenerate the original epoch-4 model's predictions. The saved epoch-4
counts still reproduce the plotted point. The other 28 files have no detected
version mismatch against the available provenance. See [MODELS.md](MODELS.md).

New training seeds, simulation seeds, hardware, and precision can change the
numerical estimates. Reproducing a statistical result does not mean reproducing
identical random shots or bit-identical trained weights. The archived counts
remain the source for the exact plotted values.
