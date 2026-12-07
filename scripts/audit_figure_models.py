"""Trace final postselectors from saved evaluation metadata, not training history."""
from pathlib import Path
from collections import defaultdict
import argparse
import io
import json
import tarfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'provenance/figure_model_evidence.json')
    args = parser.parse_args()
    inventory = json.loads((ROOT/'models/manifest.json').read_text())
    groups = defaultdict(lambda: {'count': 0, 'examples': [], 'epochs': set()})
    ignored = set()
    for archive in sorted((ROOT/'data/raw').glob('*.tar.gz')):
        with tarfile.open(archive) as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith('.npz'):
                    continue
                with np.load(io.BytesIO(tar.extractfile(member).read()), allow_pickle=False) as z:
                    if 'metadata_json' not in z.files:
                        continue
                    meta = json.loads(str(z['metadata_json'].item()))
                ckpt = meta.get('checkpoint', '')
                if not ckpt or not ckpt.endswith('.pt'):
                    continue
                if not any(r['original_checkpoint'] == ckpt for r in inventory):
                    ignored.add(ckpt)
                    continue
                group = groups[ckpt]
                group['count'] += 1
                example = str(archive.relative_to(ROOT))+'::'+member.name
                if len(group['examples']) < 3:
                    group['examples'].append(example)
                for key in ['train_epoch', 'ckpt_epoch', 'film_epoch']:
                    if key in meta:
                        group['epochs'].add(int(meta[key]))
    rows = []
    for model in inventory:
        group = groups.get(model['original_checkpoint'])
        row = {k:model[k] for k in ['family','distance','role','figures','path','original_checkpoint']}
        row['present_in_bundle'] = (ROOT/model['path']).is_file()
        row['checkpoint_status'] = model['status']
        row['exact_figure_checkpoint_available'] = model.get('exact_figure_checkpoint_available', model['status'] == 'present')
        if model['status'] == 'alternative':
            row['limitation'] = model['limitation']
        row['result_records'] = group['count'] if group else 0
        row['examples'] = group['examples'] if group else []
        row['observed_epochs'] = sorted(group['epochs']) if group else []
        if group:
            row['evidence'] = 'checkpoint named directly by saved evaluation metadata'
        elif model['family'] == 'bell_single_round_q001':
            row['evidence'] = 'saved per-shot logits have no checkpoint metadata; source pipeline is code/research/20260715/dump_logits_plain_vs_bal05.py; original archive provides the plain checkpoint'
        else:
            row['evidence'] = 'reference decoder used to generate correctness labels; dependency comes from the Bell relabeling pipeline, not a separate plotted postselector'
        rows.append(row)
    report = {'scope':'Figure-related postselectors and Bell reference decoders; d=9 d-round epoch 6 is explicitly an alternative to the unavailable evaluated epoch 4. No unused head/balanced checkpoints.',
              'models':rows, 'other_checkpoints_in_raw_archive_not_included':sorted(ignored)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    for family in dict.fromkeys(r['family'] for r in rows):
        subset=[r for r in rows if r['family']==family]
        print(f"{family}: {sum(r['present_in_bundle'] for r in subset)}/{len(subset)} present; {sum(r['result_records'] for r in subset)} result metadata records")
    print('Evidence written to',args.output)

if __name__ == '__main__':
    main()
