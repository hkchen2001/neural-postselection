# 3D (multi-round) logical Bell prep — MWPM-labeled online data

The 3D lift of the 2D online pipeline (`../online`): the Bell prep now runs
`rounds` (default `d`) syndrome-extraction rounds, so the measured record is a
space-time volume, and the **offline decoder is MWPM** (PyMatching on the
circuit's detector error model) instead of a trained network. The two-stage
generate-then-relabel pipeline collapses into one stage; the online training
target becomes

```
mwpm_agree = 1  iff  MWPM decoding of the full record predicts both Bell
                     observable flips (ell_z, ell_x) correctly
```

A student trained on it from the **measured syndrome volume only** (the
readout layer withheld, exactly like the 2D `even1` gate withholds channel 1)
learns `P(MWPM correct | measured syndromes)` — a verifier / postselection
signal, not a logical decode.

## Circuit (`circuit.py`)

Same physical convention as `standard_bell.build_bell_circuit`, assembled from
**flattened** Stim rotated-memory circuits (the un-flattened string surgery in
`standard_bell` silently mis-handles the REPEAT blocks that appear for
rounds > 1) and annotated with detectors + observables so shots batch-sample
and decode at ~10⁴–10⁵ shots/s/core:

- patch A = `rotated_memory_x`, patch B = `rotated_memory_z`;
- ideal transversal CNOT A→B after reset; `DEPOLARIZE1(p_bell)` on each
  patch-B data qubit; `rounds` extraction rounds with measurement flips `q`
  and phenomenological memory noise `DEPOLARIZE1(p_data)` on every data qubit
  of both patches **between consecutive rounds**;
- the final Bell measurement block is **perfect**: ideal second transversal
  CNOT, then noiseless data readout (A in X, B in Z) — no depolarizing or
  readout noise anywhere in that block;
- input frame fixed to `I` (a transversal Pauli frame commutes with all
  stabilizers: it changes neither syndromes nor correctness labels).

With `p_data = 0` the rounds re-measure one static noise layer (measurement
errors majority-vote away; ~15% code-capacity threshold); with `p_data = p`
the model is the standard phenomenological one, threshold ≈ 0.033.

Detector structure (discovered empirically at p = 0; the patches are an
entangled logical Bell pair, so single-patch first-round checks are
individually 50%-random and the first/final layers need cross-patch parities):

| layer        | detector                                | count            |
|--------------|------------------------------------------|------------------|
| round 1      | `A(c,1) ^ B(c,1)` (both bases)           | n_checks         |
| rounds r > 1 | `P(c,r) ^ P(c,r-1)` per patch            | 2·n_checks each  |
| final        | `RO(c) ^ A(c,R) ^ B(c,R)` (native basis) | n_checks         |

Observables: `OBSERVABLE_INCLUDE(0)` = logical-Z chain on the B Z-readout
(`ell_z`), `(1)` = logical-X chain on the A X-readout (`ell_x`). The DEM
decomposes into graphlike form (single-qubit `E_Bell` errors reduce to pure
round-1 spatial pairs after cancellations through the second tCNOT).

## Files

- `circuit.py` — `build_bell3d(...) -> Bell3DCircuit` (annotated circuit +
  record-layout helpers), `build_matching(...)` (PyMatching from the DEM).
- `generate_online_data.py` — CLI: sample → m2d convert → MWPM decode → write
  part files (atomic publish, complete parts skipped on resubmit, per-part
  reseeding so resumes regenerate exactly the missing parts).
- `verify_circuit.py` — correctness suite: p=0 triviality, probability-1 error
  injection, hand-computed detection events vs Stim's m2d converter,
  rounds=1 rate cross-check vs the independent 2D `sample_offline_shot`
  TableauSimulator path, MWPM d-scaling. Run it after touching `circuit.py`.

## Output format

See the module docstring of `generate_online_data.py`. Stored record =
`[A rounds | B rounds | readout syndrome (2·n_checks, native-basis masked, 2D
convention)]`, packed. Note the raw per-patch syndrome bits are ~50% random
(gauge); the deterministic signal lives in the cross-patch/temporal parities,
so the online student must (and can) learn those combinations — same situation
as the 2D per-patch syndromes. `mwpm_weight` (matched log-likelihood weight)
is stored as a free confidence side-channel, the MWPM analogue of
`offline_logits`.

## Environment

`neural_qec` conda env (stim + pymatching + numpy; CPU only — no GPU needed
for generation).
