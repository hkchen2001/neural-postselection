# Model inventory

The repository contains 29 checkpoint files: 22 postselectors and seven Bell reference decoders. All files have SHA-256 checksums in `models/manifest.json` and passed fresh-sample inference checks. One postselector is a later-version alternative, as detailed below.

| Family / directory under `models/` | Distances | Supplied epochs | Paper use |
|---|---|---|---|
| `bell_single_round` | 5, 7, 9, 11 | 8, 2, 4, 6 | Figs. 3, 4 |
| `bell_reference_decoder` | 5, 7, 9, 11 | 10, 10, 10, 10 | Figs. 4 |
| `bell_single_round_q001` | 5, 7, 9 | 10, 9, 8 | Figs. 3 |
| `bell_reference_decoder_q001` | 5, 7, 9 | 10, 10, 10 | Figs. 3 |
| `bell_d_round` | 5, 7, 9 | 10, 10, 6 | Figs. 4 |
| `mbqc_single_rate_noisy_readout` | 5, 7, 9 | 4, 4, 4 | Figs. 5 |
| `mbqc_single_rate_perfect_readout` | 5, 7, 9 | 3, 4, 4 | Figs. 7 |
| `mbqc_perfect_readout_film` | 5, 7, 9 | 3, 3, 3 | Figs. 8 |
| `mbqc_noisy_readout_film` | 5, 7, 9 | 3, 3, 3 | Figs. 1, 2, 5, 6, 8 |

## d-round Bell, d=9: version exception

`models/bell_d_round/d9_epoch6.pt` is epoch 6. The evaluation metadata behind Fig. 4(b) records epoch 4. The Della export report states that resumed training overwrote the original checkpoint and that its search did not recover an epoch-4 copy. We verified the supplied file’s epoch and hash locally; we did not independently repeat that remote search.

The epoch-6 model is retained for new evaluations and is marked `alternative` in the inventory. It must not be described as the model behind the archived epoch-4 counts. No figure, count table, or manuscript result was replaced. `python scripts/verify_bundle.py --require-all-models` deliberately reports this exact-checkpoint limitation; ordinary bundle verification checks the supplied files and prints the limitation.

## Roles and provenance

Bell reference decoders produce the correctness labels for fresh Bell data. They are not extra postselection curves or intermediate epochs. If a dataset already includes these labels, postselector training can consume it directly.

The q=0.01 and p=q=0.1 Bell postselectors are distinct. Identically named source files from those experiments must not be interchanged. The unused `head` and `bal05` model variants are excluded.

The original six files came from `paper_dataset.tar.gz`. The other 23 came from `figure_checkpoints.tar.gz`; all export hashes, sizes, model configurations, and stored epochs were checked. Where a saved evaluation records an epoch, it agrees with the supplied file except for the d=9 case above. For other entries the recorded source path and configuration provide provenance, rather than a comparison against a historical evaluation hash.

Detailed records:

- `models/manifest.json`: destination, original path, hash, epoch, status, and inference check.
- `provenance/figure_model_evidence.json`: paths and epochs found in saved evaluation metadata.
- `provenance/checkpoint_export_manifest.json`: the original Della export metadata.
- `provenance/checkpoint_import_validation.json`: local verification of that export.
- `provenance/pretrained_validation.json`: all 29 actual fresh-sample checks.

Training and evaluation commands are in [REPRODUCING.md](REPRODUCING.md).
