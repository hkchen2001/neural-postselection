# Offline logical Bell decoder

Stage 1 for the logical Bell pipeline. The offline dataset uses measured and
readout-derived stabilizer syndromes, not raw final data-qubit readouts and not
Stim detector events.

The primary generator is `generate_offline_data.py`. It writes:

- `structured_records`: primary NN input with axes `[layer, basis, y, x, patch]`.
- `raw_records`: flat input `[measured_syndrome, readout_syndrome]`.
- `readout_syndrome`: final readout-derived stabilizer syndrome (the noiseless
  final data readout XOR-reduced onto each check support), in the same check
  order as `syndromes`.
- `label`: four-class target `2 * ell_z + ell_x`.
- `logical_discrepancy`: explicit two-bit `(ell_z, ell_x)` target.
- `input_frame`: randomized Bell-frame sector, encoded `I=0, X=1, Y=2, Z=3`.
- `metadata_json`: circuit, noise, ordering, and shape metadata.

For `structured_records`, `layer=0` is the measured syndrome round and `layer=1`
is the readout-derived syndrome; `basis=0` is X, `basis=1` is Z; `patch=0` is A,
`patch=1` is B. Both layers use the same check container; in `layer=1` only the
patch-A **X**-checks and patch-B **Z**-checks are populated (the rest are zero) —
each patch's readout syndrome is taken in its own memory basis (A=`memory_x`→X,
B=`memory_z`→Z). Physical
noise is `DEPOLARIZE1(p_bell)` applied independently to each patch-B data qubit
(the logical frame `F_in` stays a coherent transversal Pauli).

Example:

```bash
conda run -n UF_BP python logical_bell_stim/offline/generate_offline_data.py \
  -d 3 --p-bell 0.02 --shots 1000 --seed 0 \
  --output-dir logical_bell_stim/offline/data
```

Defaults:

- `rounds = 1` — one round of syndrome extraction (the logical-Bell protocol);
  pass `-r/--rounds` to override;
- input frame is uniform over `I, X, Y, Z`;
- pass `--shots-per-frame N` to generate exactly `N` samples for each input
  frame;
- `q = p_bell`;
- final readout is noiseless by default (`--p-ro 0`);
- set `--p-ro` to add final data readout flips.

## Training the offline decoder

The decoder is a **2D CNN** over the measurement record. Each shot's flat
`raw_records` is scattered into a dense 2D image `(C, W, W)`:

- spatial `(y, x)` = the rotated-code coordinate grid, `W = 2d+1`;
- the raw scatter has 8 `layer (syndrome/readout) × basis (X/Z) × patch (A/B)`
  channels (`channel = (layer*2 + basis)*2 + patch`), which the dataloader then
  **reduces to the 4-channel Bell input** the CNN consumes
  (`data._materialize_batch`, `in_channels=4`): the measured joint parities
  `S_A^X⊕S_B^X`, `S_A^Z⊕S_B^Z` and the native-basis readout syndromes `S_A^X`,
  `S_B^Z`. (The per-patch measured syndromes are 50%-random alone — the two
  patches are an entangled Bell pair — so only the joint parity is meaningful.)

A pre-activation residual 2D ResNet (`model.py`) → global average pool → linear
head emits **4 class logits**, trained with **softmax cross-entropy** against
`label = 2*ell_z + ell_x` (`softmax` = `P(class | record)`, `argmax` = decode).

```bash
# train (per-distance; F_in=I cluster data from 20260624)
python logical_bell_stim/offline/train.py \
  "/scratch/.../logical_bell_stim/20260624/d9/frameI/bell_offline_d9_*.npz" \
  --output .../d9_bell_offline.pt --epochs 10 --batch-size 512 --device auto
# evaluate: accuracy + per-class + confusion + max-softmax postselection sweep
python logical_bell_stim/offline/evaluate.py .../d9_bell_offline.pt "<glob>" \
  --output-csv .../d9_bell_offline_thresholds.csv
```

Per-distance A100 array: `train_a100.slurm` (`--array=5,7,9,11`, `DATA_DATE=20260624`).

### What to know about this decoder

- **It's a real surface-code decoding problem.** `DEPOLARIZE1(p_bell)` errors on
  patch B leave local stabilizer-syndrome traces in both the measured (joint
  parity) and readout layers; the CNN infers the most likely logical class, like
  `logical_0_stim`. The readout syndrome must be taken in each patch's **native**
  basis (A→X, B→Z); the opposite basis is 50%-random even at zero noise (the
  patches are an entangled Bell pair). Verified: the 4 input channels are exactly
  0 at p=0 and respond correctly to injected single-qubit errors. (Decodability on
  the corrected 20260624 data — beating the class prior — is a run pending. Two
  earlier issues are fixed: a transversal-Pauli `E_Bell` that was
  syndrome-invisible, and the wrong-basis readout that was 50%-random.)
- **Single-frame only.** The model input is the record alone (no `input_frame`),
  but the label depends on the frame (`ell = decode ^ z_ref(F_in)`, and `F_in` is
  a syndrome-invisible transversal logical), so training is well-posed only on a
  single `F_in` sector. `train.py` calls `warn_if_multiframe` to flag a mixed set.
  The 20260624 data is `F_in=I` only.
- **Plain cross-entropy by default** (no `--balanced-ce`): the decoder's softmax
  must stay calibrated for the postselection sweep. Class 0 dominates the prior,
  so watch `macro_accuracy` (mean per-class recall), not plain accuracy.

## Files

- `generate_offline_data.py` — Stim → stabilizer-syndrome `.npz` (measured +
  readout-derived; one SE round, `DEPOLARIZE1(p_bell)` on patch B).
- `layout.py` — flat `raw_records` (`[measured, readout]`, 4·(d²−1) bits) →
  `(8, W, W)` grid scatter (cached in `layouts/`).
- `model.py` — `BellResNet2D` (2D pre-act ResNet, 4-class logits).
- `data.py` — streaming dataloader (`raw_records_packed` → grid → 4-channel Bell input) + in-memory back-compat.
- `train.py` — softmax-CE training; `--balanced-ce`, AMP, channels-last, auto-resume, chunking.
- `evaluate.py` — accuracy + per-class + confusion + max-softmax postselection sweep.
- `train_a100.slurm` — per-distance A100 array (d = 5,7,9,11).
