# Figure-to-data map

Figure numbers refer to the eight standalone PDFs in `figures/paper/`. Paths below are relative to the repository root. Original paths and checksums are recorded in `provenance/file_manifest.json` and `provenance/archive_manifest.json`.

| Figure | Saved plotting inputs | Evaluation sources | Plotting source snapshots |
| --- | --- | --- | --- |
| 1 | `data/figure_tables/fig01/` | `data/raw/paper_evaluation.tar.gz`; `data/raw/perfect_bulk/` | `figures/source/fig01/` |
| 2 | `data/figure_tables/fig02/` | Main archive and `data/raw/mbqc_p005_topup.tar.gz` | `figures/source/fig02/`; final vector panels included |
| 3 | `data/figure_tables/fig03/` | Main archive: Bell logits, pooled teleportation at p=0.01, and no-Bell-error reference; `data/raw/teleport_trivial.tar.gz` | `figures/source/fig03/` |
| 4 | `data/figure_tables/fig04/` | Main archive: single-round p=q=0.10, 0.06, 0.04, 0.02; `data/raw/bell_d_round.tar.gz` | `figures/source/fig04/` |
| 5 | `data/figure_tables/fig05/conditioning_counts.csv` | Main archive/top-up plus the three `mbqc_single_rate_*.tar.gz` archives | `figures/source/fig05/` |
| 6 | `data/figure_tables/fig06/full_mbqc_counts.csv` | Main archive plus MBQC p=0.005 top-up | `figures/source/fig06/build_figures.py` |
| 7 | `data/figure_tables/fig07/` | Main archive: isolated perfect-readout results (20260907), memory results (20260910), and the comparison cohorts named in the source metadata | `figures/source/shared/build_transfer_readout.py` |
| 8 | `data/figure_tables/fig08/readout_training_counts.csv` | Main archive: 20260919 perfect-readout-trained FiLM and 20260922 noisy-readout-trained FiLM | `figures/source/shared/build_transfer_readout.py` |

## Aggregation conventions that must be preserved

- The archives contain independent experimental cohorts, not interchangeable bags of counts. Do not pool all files with matching `d` and `p` together.
- The main MBQC p=0.005 top-up replaces the complete `(string splitting, d=7)`, `(string splitting, d=9)`, and `(neural, d=9)` streams in the relevant gain figures. It is not appended on top of the old pooled counts. Readout-training comparisons retain their specified cohorts.
- The current Fig. 5 baseline uses the d=9 November 5 replacement and the d=5,7 November 17 replacement. Superseded p=0.005 baseline runs and smoke runs are excluded from the packaged baseline archives. The staged aggregation CSVs under `provenance/aggregation/` document how the current table was formed; they are not alternative figures.
- Fig. 7 uses `transfer_effective_counts.csv` for the effective-resource gain. `transfer_counts.csv` retains the underlying full-memory quantities used to compute it.
- Fig. 3 and Fig. 4 signed-logit distributions use different physical noise settings. Their histogram files must not be swapped.
- The purple d-round curve in Fig. 4(b) uses p=0.025, R=d and a 50% acceptance target. The original calculation interpolates the selected error rate between neighboring thresholds. Recomputed gains are approximately 27.0861, 36.0002, and 41.0846 for d=5,7,9, matching the displayed rounded values 27.1, 36.0, 41.1.

## Figure sources and layout

The saved numerical inputs, selected plotting scripts, and final PDFs are present. Original scripts may refer to former `manuscript/figures/candidates/...` paths; those strings record the source layout and do not indicate that old candidate directories were imported. Use the provenance index to locate their current destination.

Standalone PDF/SVG artwork is retained for schematic panels. Figure assembly TeX and all manuscript LaTeX are excluded. The portable `scripts/plot_saved_panels.py` reproduces the numerical panels, including the matched d=9 colors in Figs. 3 and 4. Exact regeneration of the final composite layouts, including the manual Fig. 2 alignment, is not automated. `figures/paper/` preserves the actual current outputs byte for byte.

## Checkpoint-version exception

For Fig. 4(b), the d=9 d-round result was generated with epoch 4. The recovered
checkpoint is the later epoch 6, explicitly named
`models/bell_d_round/d9_epoch6.pt`. The archived epoch-4 result and its plotted
gain remain unchanged. The epoch-6 weights support new evaluations, not exact
regeneration of the original predictions.
