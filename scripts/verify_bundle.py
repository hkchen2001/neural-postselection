"""Verify packaged source bytes and archive members; never execute checkpoints."""
from pathlib import Path
import argparse
import hashlib
import json
import tarfile

ROOT = Path(__file__).resolve().parents[1]

def digest(blob):
    return hashlib.sha256(blob).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-all-models', action='store_true', help='Also require the exact evaluated checkpoint for every entry; a later alternative does not satisfy this condition.')
    args = parser.parse_args()
    files = json.loads((ROOT / 'provenance/file_manifest.json').read_text())
    archives = json.loads((ROOT / 'provenance/archive_manifest.json').read_text())
    models = json.loads((ROOT / 'models/manifest.json').read_text())
    errors = []
    for row in files:
        p = ROOT / row['path']
        if not p.is_file() or digest(p.read_bytes()) != row['sha256']:
            errors.append('Packaged-file checksum mismatch: ' + row['path'])
    count = 0
    for row in archives:
        p = ROOT / row['path']
        if not p.is_file() or digest(p.read_bytes()) != row['sha256']:
            errors.append('Archive checksum mismatch: ' + row['path'])
            continue
        expected = {m['member']: m for m in row['members']}
        with tarfile.open(p) as archive:
            members = archive.getmembers()
            if len(members) != len(expected) or {m.name for m in members} != set(expected):
                errors.append('Archive member list mismatch: ' + row['path'])
            for member in members:
                if not member.isfile() or member.name not in expected:
                    errors.append('Unexpected archive member: ' + member.name)
                    continue
                original = expected[member.name]
                blob = archive.extractfile(member).read()
                if len(blob) != original['bytes'] or digest(blob) != original['sha256']:
                    errors.append('Member checksum mismatch: ' + member.name)
                count += 1
    missing = []
    alternatives = []
    for row in models:
        p = ROOT / row['path']
        if row['status'] not in {'present', 'missing', 'alternative'}:
            errors.append('Unknown model status: ' + row['path'])
        if row['status'] == 'alternative':
            alternatives.append(row)
        if row['status'] == 'missing':
            missing.append(row['path'])
            if p.exists():
                errors.append('New model needs inventory verification: ' + row['path'])
        elif not p.is_file() or digest(p.read_bytes()) != row['sha256']:
            errors.append('Model checksum mismatch: ' + row['path'])
    prohibited = {'.tex', '.bib', '.bbl', '.sty', '.cls', '.aux', '.blg'}
    for p in ROOT.rglob('*'):
        if '.git' not in p.parts and p.is_file() and p.suffix.lower() in prohibited:
            errors.append('Excluded manuscript source found: ' + str(p.relative_to(ROOT)))
    if args.require_all_models and missing:
        errors.append(f'{len(missing)} required checkpoints are still missing.')
    if args.require_all_models and alternatives:
        errors.extend('Exact evaluated checkpoint unavailable: ' + row['limitation'] for row in alternatives)
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'PASS: {len(files)} packaged files and {count} evaluation archive members match their recorded hashes.')
    print(f'Models: {len(models)-len(missing)} supplied; {len(missing)} files missing; {len(alternatives)} explicitly marked later-version alternative.')
    for row in alternatives:
        print('LIMITATION: ' + row['limitation'])
    print('No manuscript LaTeX or bibliography files found. This check does not validate inference or end-to-end reproduction.')

if __name__ == '__main__':
    main()
