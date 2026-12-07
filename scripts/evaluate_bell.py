"""Evaluate a supplied single-round Bell postselector on fresh simulated samples.

Use --family q001 for Fig. 3(c)'s p=0.1, q=0.01 model; use single-round for
Fig. 4 and its lower-noise evaluations. The matching supplied reference decoder
produces correctness labels. No balanced-model checkpoint or training data is
required. Output includes logits, correctness labels, signed logits, and counts.
"""
from pathlib import Path
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/'code/research'
sys.path.insert(0, str(SRC/'logical_bell_stim'))
from offline.generate_offline_data import generate_dataset
from online.generate_online_data import load_offline_model, infer_input_repr, relabel_file
from online.data import build_online_dataloader


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=['single-round', 'q001'], required=True)
    parser.add_argument('--distance', type=int, choices=[5, 7, 9, 11], required=True)
    parser.add_argument('--p', type=float, default=.1, help='Physical Bell preparation error rate.')
    parser.add_argument('--q', type=float, help='Measurement error rate; default p for single-round, 0.01 for q001.')
    parser.add_argument('--shots', type=int, default=1024)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.shots <= 0 or args.batch_size <= 0 or args.threads <= 0:
        parser.error('shots, batch-size, and threads must be positive')
    q = args.q if args.q is not None else (.01 if args.family == 'q001' else args.p)
    if not 0 <= args.p <= 1 or not 0 <= q <= 1:
        parser.error('p and q must lie between zero and one')
    if args.family == 'q001' and args.distance == 11:
        parser.error('The q001 paper family has checkpoints only for distances 5, 7, and 9.')
    if args.output.exists():
        parser.error('Output already exists; choose a new output path.')
    torch.set_num_threads(args.threads)
    suffix = '_q001' if args.family == 'q001' else ''
    gate_path = ROOT/f'models/bell_single_round{suffix}/d{args.distance}.pt'
    reference_path = ROOT/f'models/bell_reference_decoder{suffix}/d{args.distance}.pt'
    device = torch.device(args.device)
    spec = importlib.util.spec_from_file_location('bell_sweep', SRC/'20260704/postselect_online.py')
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    gate, gate_meta = sweep.load_model(gate_path, device)
    reference = load_offline_model(reference_path, device)
    reference_repr = infer_input_repr(reference)
    logits, labels = [], []
    with tempfile.TemporaryDirectory(prefix='bell-evaluation-') as td:
        tmp = Path(td)
        for batch_index, start in enumerate(range(0, args.shots, args.batch_size)):
            count = min(args.batch_size, args.shots-start)
            raw, labeled = tmp/'raw.npz', tmp/'labeled.npz'
            with contextlib.redirect_stdout(io.StringIO()):
                generate_dataset(distance=args.distance, p_bell=args.p, q=q, rounds=1,
                    shots=count, shots_per_frame=None, seed=args.seed+batch_index,
                    output=raw, frame_probs_text='1,0,0,0', p_ro=0)
                relabel_file(src=raw, dst=labeled, model=reference, checkpoint=reference_path,
                    input_repr=reference_repr, device=device, batch_size=count, overwrite=True)
            loader = build_online_dataloader([labeled], batch_size=count, shuffle_files=False,
                shuffle_samples=False, seed=args.seed, num_workers=0, pin_memory=False,
                target_key='offline_agree')
            batch = next(iter(loader))
            assert batch['inputs'].shape[1:] == (1, args.distance+1, args.distance+1)
            z = gate(batch['inputs'].to(device))['confidence_logit'].float().cpu().numpy().reshape(-1)
            assert len(z) == count and np.isfinite(z).all()
            logits.append(z)
            labels.append(batch['y'].cpu().numpy().astype(bool).reshape(-1))
    logits = np.concatenate(logits).astype(np.float32)
    correct = np.concatenate(labels)
    thresholds = np.linspace(-15, 25, 401, dtype=np.float32)
    order = np.argsort(logits)
    positions = np.searchsorted(logits[order], thresholds, side='left')
    suffix_correct = np.r_[np.cumsum(correct[order][::-1], dtype=np.int64)[::-1], 0]
    kept = len(logits)-positions
    kept_correct = suffix_correct[positions]
    metadata = {'family': args.family, 'distance': args.distance, 'p_bell': args.p, 'q': q,
        'readout_error_probability': 0, 'shots': args.shots, 'batch_size': args.batch_size,
        'seed': args.seed, 'checkpoint': str(gate_path.relative_to(ROOT)),
        'checkpoint_sha256': hashlib.sha256(gate_path.read_bytes()).hexdigest(),
        'checkpoint_epoch': int(gate_meta['epoch']),
        'reference_checkpoint': str(reference_path.relative_to(ROOT)),
        'reference_sha256': hashlib.sha256(reference_path.read_bytes()).hexdigest(),
        'reference_input_repr': reference_repr,
        'postselector_input': 'measured joint parity only; final readout withheld',
        'label': 'reference decoder prediction agrees with true logical observable',
        'scope': 'Fresh Monte Carlo samples; original archived counts remain the source for exact replotting.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as handle:
        np.savez_compressed(handle, logits=logits, y=correct.astype(np.int8),
            signed_logit=(2*correct.astype(np.int8)-1)*np.abs(logits),
            logit_thresholds=thresholds, n_total=np.int64(len(logits)),
            n_correct=np.int64(correct.sum()), n_kept=kept, n_kept_correct=kept_correct,
            acceptance_rate=kept/len(logits), baseline_error=1-float(correct.mean()),
            postselected_error=np.where(kept>0, 1-kept_correct/np.maximum(kept, 1), np.nan),
            metadata_json=np.array(json.dumps(metadata)))
    print(f'Wrote {args.shots} fresh labeled scores and threshold counts to {args.output}')


if __name__ == '__main__':
    main()
