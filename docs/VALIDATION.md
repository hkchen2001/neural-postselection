# Validation performed

Checked on 2026-12-07 using Python 3.11 and `requirements-runtime.txt`.
Machine-readable commands, attempts, exit codes, and model checks are retained
in `provenance/validation_results.json`.

| Check | Observed outcome | Scope |
|---|---|---|
| Bell reference decoder, relabeling, single-round postselector | Passed | Fresh d=5 toy cohorts; one epoch |
| d-round Bell data generation and training | Passed | d=5, 32 shots; one epoch |
| Single-rate MBQC generation and training | Passed for noisy and perfect readout | d=5, 128 shots each; one epoch |
| FiLM collection, merging, training | Passed for noisy and perfect readout | d=5, one noise cell; one training step |
| Supplied checkpoints | All 29 loaded and returned finite logits, including the marked epoch-6 alternative | Eight fresh inputs per checkpoint; visible-only postselectors and appropriate full-record/readout reference-decoder inputs |
| Supplied FiLM memory evaluation | Passed for d=5,7,9 | 32 calibration samples and 100 block budget each |
| String-splitting memory evaluation | Passed | d=5, small calibration/evaluation budgets |
| d-round Bell streaming evaluation | Passed | Smoke-trained model, 32 shots |
| Saved numerical plots | All eight figure groups rendered and visually checked | Figs. 1–4 quantitative panels; Figs. 5–8 complete numerical plots |

These checks do not demonstrate model convergence, reproduce paper-scale LER
estimates, or validate weights that are not supplied. They do not certify every
production parameter combination. Original evaluation data and accepted figure
PDFs were not changed.

## Checkpoint import and complete model-interface check

The subsequent Della export supplied the 23 previously unresolved files. All
23 SHA-256 hashes, sizes, stored epochs, and configurations matched its manifest
(JSON arrays are normalized from checkpoint tuples when comparing configs).
The d=9 d-round model is epoch 6, while its saved evaluation records epoch 4;
this is explicitly retained as a later-version alternative.

`check_pretrained.py` was expanded and run on all 29 supplied files, including
fresh Bell correctness-label generation with the supplied reference decoders.
Every checkpoint loaded and returned finite logits. The report is
`provenance/pretrained_validation.json`. This is not a paper-scale LER check,
and successful inference does not remove the epoch-4/epoch-6 distinction.

## Review of the publication bundle

A separate copy containing only files eligible for Git publication was checked,
without the original project directory or ignored caches. `pip check` reported
no broken requirements. All README plotting, model, and training-smoke commands
passed. The documented 1,024-shot MBQC dataset example and four-epoch training
example also passed unchanged.

Small fresh evaluations passed for noisy-readout FiLM memory, perfect-readout
FiLM memory, single-rate memory, string splitting, both single-round Bell model
families, d-round Bell, and pooled teleportation. The new Bell entry point uses
only the released plain postselector and its reference decoder. Threshold counts
were compared directly with the saved per-shot outputs.

Commands and outcomes are recorded in `provenance/release_review.json`.
These checks use the validated runtime environment; they are not an independent
installation test on every operating system or a production-scale rerun.

## Publication cleanup recheck

On 2026-12-07, all 13 commands recorded in `provenance/release_review.json`
were rerun successfully in a new publication-only copy on macOS 26.6.2
(Apple Silicon), using the existing Python 3.11.6 runtime environment. This
checks source imports, input loading, output writing, all eight numerical
figure groups, all 29 supplied checkpoints, small training workflows, and
fresh neural/string-splitting evaluations. It is not a fresh macOS dependency
installation test or a paper-scale reproduction.

All 16 SLURM files passed shell syntax checks after removing personal email
notification directives. All 16 environment-configured research entry points
passed `--help` checks without loading third-party packages or starting a run.
Original cluster configurations and production snapshots remain historical
records; configure their paths explicitly as described in REPRODUCING.md.
