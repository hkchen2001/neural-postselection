"""Check all supplied checkpoints on fresh simulated samples.

Postselectors receive visible inputs only. Bell reference decoders receive their
recorded full/readout input representation. This checks interfaces and finite
logits, not paper-scale error rates. The d=9 d-round epoch-6 alternative is
reported explicitly; it is not the epoch-4 model behind the archived figure.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'code/research'
sys.path[:0] = [str(SRC/'logical_bell_stim'), str(SRC/'mixing-p-training'),
               str(SRC/'20260824')]
from offline.generate_offline_data import generate_dataset
from offline.data import _load_shard, _materialize_batch
from online.data import build_online_dataloader
from online.generate_online_data import load_offline_model, infer_input_repr, relabel_file
from bell3d.circuit import build_bell3d
from bell3d.data import get_grid_layout
from model_film import load_film_checkpoint
from model_st import STConfig, build_model as build_st_model
from build_circuit import build_circuit


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=ROOT/'outputs/pretrained_check.json')
    args = ap.parse_args()
    torch.set_num_threads(1)
    device = torch.device('cpu')
    bell_sweep = load_module('bell_sweep', SRC/'20260704/postselect_online.py')
    bell3d_sweep = load_module('bell3d_sweep', SRC/'20260718/postselect_bell3d.py')
    inventory = json.loads((ROOT/'models/manifest.json').read_text())
    by_family_d = {(r['family'], r['distance']): r for r in inventory}
    rows = []
    with tempfile.TemporaryDirectory(prefix='neural-postselection-check-') as tmp:
        tmp = Path(tmp)
        def bell_data(d, q):
            path = tmp/f'bell_d{d}_q{q}.npz'
            if not path.exists():
                generate_dataset(distance=d, p_bell=.1, q=q, rounds=1, shots=8,
                                 shots_per_frame=None, seed=271828+d, output=path,
                                 frame_probs_text='1,0,0,0', p_ro=0)
            return path

        for row in inventory:
            family, d = row['family'], row['distance']
            checkpoint = ROOT/row['path']
            assert checkpoint.is_file(), checkpoint
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            assert digest == row['sha256'], checkpoint
            ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
            representation = ''
            if family.startswith('bell_reference_decoder'):
                q = .01 if family.endswith('q001') else .1
                path = bell_data(d, q)
                model = load_offline_model(checkpoint, device)
                representation = infer_input_repr(model)
                shard = _load_shard(path, 'label')
                x = _materialize_batch(shard, np.arange(8), path, representation)['inputs']
                z = model(x)['class_logits']
                assert z.shape == (8, 4)
            elif family.startswith('bell_single_round'):
                q = .01 if family.endswith('q001') else .1
                path = bell_data(d, q)
                reference_family = 'bell_reference_decoder_q001' if q == .01 else 'bell_reference_decoder'
                ref_path = ROOT/by_family_d[(reference_family, d)]['path']
                ref = load_offline_model(ref_path, device)
                labeled = tmp/f'labeled_d{d}_q{q}.npz'
                relabel_file(src=path, dst=labeled, model=ref, checkpoint=ref_path,
                             input_repr=infer_input_repr(ref), device=device,
                             batch_size=8, overwrite=False)
                loader = build_online_dataloader([labeled], batch_size=8,
                    shuffle_files=False, shuffle_samples=False, seed=1,
                    num_workers=0, pin_memory=False, target_key='offline_agree')
                x = next(iter(loader))['inputs']
                assert x.shape == (8, 1, d+1, d+1)
                model, _ = bell_sweep.load_model(checkpoint, device)
                z = model(x)['confidence_logit'].reshape(-1)
                representation = 'measured joint parity only; final readout withheld'
                assert z.shape == (8,)
            elif family == 'bell_d_round':
                circuit = build_bell3d(distance=d, rounds=d, q=.025, p_bell=.025, p_data=.025)
                sample = circuit.circuit.compile_sampler(seed=161803+d).sample(8)
                layout = get_grid_layout(d, d)
                n, rounds, width = layout.n_checks, layout.rounds, layout.grid_width
                records = circuit.raw_records(sample)
                bits = records[:, :2*rounds*n].reshape(8, 2, rounds, n).astype(np.float32)
                dense = np.zeros((8, 2, rounds, width*width), dtype=np.float32)
                dense[:, :, :, layout.cell_index] = bits
                x = torch.from_numpy(dense.reshape(8, 2, rounds, width, width))
                model, _ = bell3d_sweep.load_model(checkpoint, device)
                assert model.input_format == 'raw'
                z = model(x)['confidence_logit'].reshape(-1)
                representation = 'historical raw measured volumes; final readout withheld'
                assert z.shape == (8,)
            elif family.startswith('mbqc_'):
                ro = 0 if 'perfect_readout' in family else .025
                circuit = build_circuit(d, p=.025, q=.025, p_readout=ro)
                det = circuit.compile_detector_sampler(seed=314159+d).sample(8)
                visible = det.reshape(8, d+1, d-1, d)[:, 1:-1]
                x = torch.from_numpy(visible.copy()).float().unsqueeze(1)
                assert x.shape == (8, 1, d-1, d-1, d)
                if family.endswith('_film'):
                    model, _ = load_film_checkpoint(checkpoint, 'cpu')
                    model.eval()
                    z = model(x, p=.025)['confidence_logit'].reshape(-1)
                else:
                    model = build_st_model(STConfig(**ck['model_config']))
                    state = ck.get('uncompiled_model_state_dict', ck['model_state_dict'])
                    model.load_state_dict(state)
                    model.eval()
                    z = model(x)['confidence_logit'].reshape(-1)
                representation = 'visible detector volume; initial and final layers withheld'
                assert z.shape == (8,)
            else:
                raise ValueError(f'Unknown model family: {family}')
            assert bool(torch.isfinite(z).all()), checkpoint
            record = {'path': row['path'], 'family': family, 'distance': d,
                      'role': row['role'], 'sha256': digest, 'epoch': int(ck['epoch']),
                      'input_shape': list(x.shape), 'output_shape': list(z.shape),
                      'input_representation': representation, 'finite_logits': True,
                      'checkpoint_status': row['status']}
            if row['status'] == 'alternative':
                record['limitation'] = row['limitation']
            rows.append(record)
            print(f"PASS {row['path']} epoch {ck['epoch']} ({row['status']})", flush=True)
    report = {'scope': 'Fresh simulated samples, actual Bell correctness-label generation, checkpoint loading and finite logits. No statistical LER agreement claim.',
              'checks': rows, 'alternative_checkpoints': [r['path'] for r in rows if r['checkpoint_status']=='alternative']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(f'PASS: all {len(rows)} supplied checkpoints loaded and scored fresh inputs; {len(report["alternative_checkpoints"])} explicitly marked alternative.')


if __name__ == '__main__':
    main()
