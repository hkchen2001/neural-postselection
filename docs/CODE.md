# Scientific code entry points

All paths in the table are relative to `code/research/`.

| Experiment/component | Source entry points |
| --- | --- |
| Single-round Bell circuit and full-record reference decoder | `logical_bell_stim/standard_bell.py`, `logical_bell_stim/offline/` |
| Single-round online postselector | `logical_bell_stim/online/model.py`, `logical_bell_stim/online/train.py`, `20260704/postselect_online.py` |
| Bell signed-logit evaluation | Portable entry point: `scripts/evaluate_bell.py` at the repository root; saved plotting inputs: `data/figure_tables/fig03/` and `fig04/` |
| d-round Bell circuit, gate, and evaluation | `logical_bell_stim/bell3d/`, `20260718/postselect_bell3d.py`, `20260718/postselect_bell3d_stream.py` |
| Pooled teleportation memory | `teleportation/`, `20260720/run_pooled_teleport.py` |
| Perfect-resource teleportation reference | `20260802/run_nobell_baseline.py` |
| MBQC circuit and space-time network | `20260824/build_circuit.py`, `20260824/model_st.py`, `20260824/train_attn.py` |
| Streaming isolated-resource evaluation | `20260828/postselect_stream_lowp.py`, `20260919/stream_film.py` |
| MBQC resource assembly and memory decoding | `20260831/MBQC/postselect_chain.py`, `chain_stitch.py`, `chain_windows.py` in that directory |
| FiLM architecture and training | `mixing-p-training/model_film.py`, `mixing-p-training/train_film.py` |
| FiLM memory evaluation | `20260919/MBQC/chain_film.py`, `20260922/MBQC/chain_film.py` |
| String-splitting score | `20260928/MBQC/pg_scorer.py`, `postselectedqec-main/src/gap_estimation.py` |

The date directories are retained because the original programs import one another using their relative locations. This is an organizational snapshot, not a rewritten scientific implementation.

`code/production_snapshots/` retains code revisions recovered with particular production bundles when they differ from the corresponding local source. These revisions must be matched to the experiment using their source archive and recorded hashes. Do not silently replace them with the newest local code.

## Dependencies and validation

`requirements-runtime.txt` records the Python 3.11 environment used for the
small CPU integration checks. `requirements-analysis.txt` is the earlier,
analysis-only environment; install one environment specification, not both.

[REPRODUCING.md](REPRODUCING.md) provides executable examples and production
configuration references. [VALIDATION.md](VALIDATION.md) records what was run.
The selected research modules use repository-relative source imports. Historical
cluster defaults remain in some evaluation scripts, so explicitly supply model,
data, and output paths as shown in the reproduction instructions.

The `20260831/MBQC/postselect_chain.py` entry point is the production-bundle
revision that supports both neural and string-splitting scoring. Its exact source
is recorded in `provenance/file_manifest.json`. Original source hashes and local
import-path adaptations are recorded in `provenance/portability_changes.json`.

Generating data, training, and evaluating have been exercised on small examples.
No paper-scale training or Monte Carlo run was launched. Test-generated weights
are temporary validation artifacts and are not distributed as final checkpoints.

## Historical source versus runnable entry points

The public commands are documented in [REPRODUCING.md](REPRODUCING.md).
`docs/original/`, `configs/original/`, `figures/source/`, and production snapshots
preserve experimental context and may mention paths or auxiliary experiments
not included here. For example, the original
`20260715/dump_logits_plain_vs_bal05.py` compares two models and requires an
unused balanced-model checkpoint; use `scripts/evaluate_bell.py` to evaluate
the released plain model alone. For saved-data plotting use
`scripts/plot_saved_panels.py`, which needs no historical directory layout.
