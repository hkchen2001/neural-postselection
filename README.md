# Neural postselection

Code, pretrained models, evaluation results, and figure materials for **Online Neural Postselection of Fault-Tolerant Quantum Resources**.

This repository accompanies the manuscript. The current contents correspond to manuscript commit `5a3e94d536541163b9c9520785734611658fa590`.

## Contents

| Directory | Contents |
| --- | --- |
| `code/research/` | Selected model definitions, simulation, training, and evaluation source modules. Date-based subdirectories preserve existing Python imports. |
| `code/production_snapshots/` | Distinct source revisions bundled with production results; retained where they differ from the research-tree version. |
| `models/` | Final evaluation checkpoints grouped by experiment, with a manifest recording provenance and one explicitly marked later-version alternative. |
| `data/raw/` | Selected evaluation counts and logit samples, plus ideal-resource simulation results. No original training dataset. |
| `data/figure_tables/fig01/` … `fig08/` | Numerical tables and histogram arrays used by each paper figure. |
| `figures/source/` | Selected plotting scripts and standalone vector artwork, grouped by figure. |
| `figures/paper/` | The eight standalone figure PDFs currently included in the manuscript. |
| `configs/original/` | Original training/evaluation job configurations, with personal email notification directives removed. |
| `provenance/` | File hashes, original source locations, selected archive members, and aggregation records. |
| `scripts/` | Bundle verification, numerical plotting, model checks, and small training integration runs. |
| `docs/` | Figure-to-data mapping, code entry points, and model provenance. |

The manuscript LaTeX, bibliography, full-paper PDF, old candidate figures, and training datasets are excluded.

## Quick start

Clone the repository and run the following commands from its root, using Python 3.11:

```bash
git clone https://github.com/hkchen2001/neural-postselection.git
cd neural-postselection
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-runtime.txt
python scripts/verify_bundle.py
python scripts/plot_saved_panels.py
python scripts/check_pretrained.py
```

If you downloaded a ZIP instead, unzip it and open a terminal in the extracted
repository directory, then start with the virtual-environment command.

The plotting command reads the archived figure tables and writes quantitative
panels for Figs. 1–4 and complete numerical Figs. 5–8 to `outputs/figures/`.
The accepted full figure PDFs, including schematics, are in `figures/paper/`.
To render one figure group, use `python scripts/plot_saved_panels.py --figure 4`.
The inference check loads all 29 supplied checkpoints on freshly
simulated inputs, using the appropriate visible-only or reference-decoder record.
It checks loading, Bell labeling, and finite logits, not LER accuracy.

To check dataset generation and training on small CPU examples:

```bash
python scripts/smoke_pipeline.py --output outputs/smoke
```

See [reproduction instructions](docs/REPRODUCING.md) for training routes,
production configurations, and evaluation commands, [the figure map](docs/FIGURES.md)
for data provenance, and [validation results](docs/VALIDATION.md) for the checks performed.

## Coverage and one checkpoint-version exception

- Saved evaluation inputs and numerical tables are supplied for all eight figures.
- All model families have supplied checkpoints: 22 postselectors and seven Bell
  reference decoders. All 29 files passed loading and fresh-sample inference checks.
- **Fig. 4(b), d-round Bell, d=9:** the saved result used epoch 4, while the
  recovered checkpoint is epoch 6 from the same training run. It is explicitly
  named `models/bell_d_round/d9_epoch6.pt`. It can be used for new evaluations,
  but is not the checkpoint that generated the archived gain of 41.1. The
  epoch-4 evaluation counts remain available for exact replotting. See
  [the model inventory](docs/MODELS.md).
- Small data-generation and training runs passed for the Bell, d-round Bell,
  single-rate MBQC, and FiLM routes. Small memory evaluations passed with the
  supplied noisy-readout FiLM models and with string splitting. These checks
  establish executable interfaces, not paper-scale statistical agreement.
- The portable plotting command preserves recorded values and intervals. It
  produces numerical panels; some final schematic/composite layouts are supplied
  as vector artwork rather than regenerated automatically.

## Attribution and licensing

Original project code is provided under the [MIT License](LICENSE). Original evaluation data, model weights, and figure artwork are provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see [LICENSE-DATA](LICENSE-DATA)). CC BY 4.0 applies to `data/`, checkpoint files in `models/`, `figures/paper/`, and PDF/SVG artwork in `figures/source/`; plotting scripts remain under MIT.

The collaborator-origin `code/research/postselectedqec-main/src/gap_estimation.py` is included under MIT with the contributor's permission. Its source attribution is retained in [code/third_party_notices/README.md](code/third_party_notices/README.md). Other third-party materials retain their original terms.

If you use these materials in research, please cite **Online Neural Postselection of Fault-Tolerant Quantum Resources**. Bibliographic details will be added when available.
