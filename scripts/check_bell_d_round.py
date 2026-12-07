"""Recompute Fig. 4(b)'s d-round gain using the original LER interpolation."""
from pathlib import Path
import csv
import io
import json
import tarfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def main():
    with (ROOT/'data/figure_tables/fig04/d_round_recorded_gains.csv').open() as f:
        expected = {int(r['d']): float(r['gain_50pct']) for r in csv.DictReader(f)}
    with tarfile.open(ROOT/'data/raw/bell_d_round.tar.gz') as archive:
        print('d   shots       baseline LER   selected LER   gain at 50%   plotted gain')
        for d in (5, 7, 9):
            name = f'20260718/results_bell3d_postsel/d{d}_bell3d_postsel.npz'
            with np.load(io.BytesIO(archive.extractfile(name).read()), allow_pickle=False) as z:
                metadata = json.loads(str(z['metadata_json'].item()))
                n = int(z['n_total'])
                base = float(z['baseline_error'])
                kept = z['n_kept'].astype(float)
                wrong = kept-z['n_kept_correct'].astype(float)
                acc = z['acceptance_rate'].astype(float)
                err = z['postselected_error'].astype(float)
                assert metadata['distance'] == d and n == 2_000_000
                assert np.isclose(base, (n-int(z['n_correct']))/n)
                assert np.allclose(acc, kept/n)
                good = np.isfinite(err) & (acc > 0)
                assert np.allclose(err[good], wrong[good]/kept[good])
                order = np.argsort(acc[good])
                a, e, w = acc[good][order], err[good][order], wrong[good][order]
                assert a.min() <= .5 <= a.max()
                j = np.searchsorted(a, .5)
                lo, hi = max(j-1, 0), min(j, len(a)-1)
                assert w[lo] > 0 and w[hi] > 0
                selected = float(np.interp(.5, a, e))
                gain = base/selected
                assert round(gain, 1) == expected[d]
                print(f'{d}   {n:<10d}  {base:.7f}      {selected:.7f}      {gain:.4f}       {expected[d]:.1f}')
    print('PASS: saved integer tallies and all three displayed rounded gains agree.')

if __name__ == '__main__':
    main()
