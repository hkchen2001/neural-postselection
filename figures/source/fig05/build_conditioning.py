"""Replace Figure 5(d,e) baseline counts with the completed 1109 rerun.

Run from any directory with Python, NumPy, SciPy, and Matplotlib installed.
Retain the existing figure's other cells and its rendering conventions.
"""
from pathlib import Path
import csv
import hashlib
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/conditioning-20261117-mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/private/tmp/conditioning-20261117-cache')
import numpy as np
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
PRIOR = OUT.parent / 'conditioning_exact_baseline_20261105/conditioning_counts.csv'
PACK = ROOT / 'EA_partial_gap_estimation/fig5de_d5_d7_p005_20261117'
ALPHAS = np.array([1., .8, .6, .5, .4, .2])


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replaced(row):
    return row['model'] == 'single' and int(row['d']) in (5, 7) and float(row['p']) == .005


verified = {}
for line in (PACK / 'MANIFEST.sha256').read_text().splitlines():
    expected, name = line.split(maxsplit=1)
    assert sha256(PACK / name) == expected, name
    verified[name] = expected

original = read_csv(PRIOR)
rows = [row.copy() for row in original if not replaced(row)]
superseded = [row for row in original if replaced(row)]
assert len(superseded) == 10
reported = read_csv(PACK / 'pooled_d5_d7_p005.csv')
aligned = read_csv(PACK / '20261110_fig5_alignment/aligned_counts.csv')
run_records = []
checkpoints = {}
for d, seeds, budget, array in [
    (5, range(50501, 50504), 50_000_000, 17252606),
    (7, range(50701, 50707), 100_000_000, 17252607),
]:
    totals = np.zeros((3, len(ALPHAS)), dtype=np.int64)
    blocks = 0
    checkpoint_hashes = set()
    code_hashes = set()
    for task, seed in enumerate(seeds, 1):
        path = PACK / f'20261109_fig5_de/eval/d{d}_chain_p005_s{seed}.npz'
        sidecar = json.loads(path.with_suffix('.provenance.json').read_text())
        log = (PACK / f'20261109_fig5_de/logs/fig5de_d{d}_p005_{array}_{task}.txt').read_text()
        assert all(token in log for token in ['SHARD COMPLETE', 'TALLY CHECK PASSED', '=== done ==='])
        assert 'Traceback' not in log
        assert sidecar['mode'] == 'production' and sidecar['checks_pre'] == 'PASSED'
        assert sidecar['result']['checks_post'] == 'PASSED'
        assert sidecar['result']['reached_budget'] is True
        assert sidecar['checkpoint_epoch'] == 4 and sidecar['train_args']['arch'] == 'st_attn'
        assert all(f'd{d}_p0.025_q0.025_ro0.025_ID' in name for name in sidecar['train_args']['data'])
        assert int(sidecar['driver_env']['SEED']) == seed
        assert sidecar['driver_env']['TIE_BREAK'] == '1'
        checkpoint_hashes.add(sidecar['checkpoint_sha256'])
        code_hashes.add(sidecar['code_sha256']['20260831/MBQC/postselect_chain.py'])
        with np.load(path, allow_pickle=False) as z:
            metadata = json.loads(str(z['metadata_json'].item()))
            assert metadata['distance'] == d and metadata['seed'] == seed
            assert metadata['p'] == metadata['q'] == metadata['p_readout'] == .005
            assert metadata['rounds'] == 10 * d and metadata['n_blocks_per_chain'] == 10
            assert metadata['block_visible_layers'] == d - 1 and metadata['scorer'] == 'nn'
            assert metadata['decoder'] == 'pymatching 2.4.0 from chain DEM'
            assert metadata['tie_break'] is True and 'randomized tie-break' in metadata['tau_source']
            assert metadata['checkpoint'] == sidecar['checkpoint']
            assert metadata['checkpoint'].endswith(f'20260828/models_st_p025/d{d}_st_attn.pt')
            assert metadata['ckpt_input_variant'] == dict(drop_final_layer=True, drop_initial_layer=True, pf_bulk=False)
            assert np.array_equal(z['acceptance_grid'], ALPHAS)
            assert int(z['n_blocks_seen']) == budget
            assert np.array_equal(z['n_chains'], z['n_accepted'] // 10)
            assert np.all((z['n_wrong'] >= 0) & (z['n_wrong'] <= z['n_chains']))
            assert z['n_accepted'][0] == budget and np.all(np.diff(z['n_accepted']) <= 0)
            for key in ['n_accepted', 'n_chains', 'n_wrong']:
                assert np.array_equal(z[key], sidecar['result'][key])
            totals += np.stack([z[key] for key in ['n_accepted', 'n_chains', 'n_wrong']])
            blocks += budget
        run_records.append(dict(file=str(path.relative_to(ROOT)), seed=seed, distance=d,
                                sha256=sha256(path), metadata=metadata))
    assert len(checkpoint_hashes) == len(code_hashes) == 1
    checkpoints[d] = dict(checkpoint_sha256=checkpoint_hashes.pop(), driver_sha256=code_hashes.pop())
    for alpha, (accepted, n, k) in zip(ALPHAS, totals.T):
        n, k = int(n), int(k)
        lo = 0. if k == 0 else float(beta.ppf(.025, k, n-k+1))
        hi = 1. if k == n else float(beta.ppf(.975, k+1, n-k))
        row = dict(model='single', d=d, p=.005, target_alpha=float(alpha),
                   actual_alpha=float(accepted / blocks), n=n, w=k, seeds=len(seeds),
                   P_L=k/n, low95=lo, high95=hi)
        report = next(r for r in reported if int(r['d']) == d and float(r['target_acceptance']) == alpha)
        assert (n, k) == (int(report['memories']), int(report['failures']))
        assert np.allclose([row['actual_alpha'], k/n, lo, hi],
                           [float(report[key]) for key in ['measured_acceptance', 'P_L', 'low95', 'high95']],
                           rtol=1e-12, atol=0)
        reference = next(r for r in aligned if replaced(r) and int(r['d']) == d and float(r['target_alpha']) == alpha)
        for key in row:
            if key != 'model':
                assert np.isclose(float(row[key]), float(reference[key]), rtol=1e-12, atol=0), key
        rows.append(row)

assert [r for r in rows if not replaced(r)] == [r for r in original if not replaced(r)]
assert len(rows) == len(original) + 2
write_csv('conditioning_counts.csv', rows)
write_csv('superseded_baseline_counts.csv', superseded)
audit = dict(
    source_archive=str(PACK.relative_to(ROOT)) + '.tar.gz',
    archive_sha256=sha256(PACK.with_suffix('.tar.gz')),
    prior_counts=str(PRIOR.relative_to(ROOT)), prior_counts_sha256=sha256(PRIOR),
    replaced_cells=['single,d5,p0.005', 'single,d7,p0.005'],
    pooling='Sum independent production-shard integer counts at each nominal acceptance; actual acceptance = accepted/proposed blocks; P_L = wrong/completed 10-block memories.',
    intervals='Pointwise 95% Clopper-Pearson, conditional on checkpoint and calibrations; no training-seed uncertainty.',
    exclusions='Superseded non-randomized d5/d7 baseline, smoke runs, and all other bundled alignment updates. Other prior figure cells retained exactly.',
    checkpoints=checkpoints, runs=run_records, verified_manifest_entries=verified,
    command='python3 manuscript/figures/candidates/conditioning_baseline_20261117/build_conditioning.py',
    generator_sha256=sha256(Path(__file__)),
)
(OUT / 'provenance.json').write_text(json.dumps(audit, indent=2) + '\n')
print(f'Verified {len(verified)} hashes and {len(run_records)} production shards; updated 12 points.')

plt.rcParams.update({'font.family':'serif', 'font.serif':['STIXGeneral'], 'mathtext.fontset':'stix',
    'font.size':8, 'axes.labelsize':9, 'axes.titlesize':9, 'axes.linewidth':.8,
    'xtick.labelsize':7.5, 'ytick.labelsize':7.5, 'xtick.direction':'in', 'ytick.direction':'in',
    'xtick.top':True, 'ytick.right':True, 'pdf.fonttype':42})
fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.7))
fig.subplots_adjust(left=.09, right=.99, bottom=.10, top=.86, hspace=.42, wspace=.38)
styles = {'single':('.4','s','--','white'), 'film':('#3178B8','o','-','#3178B8')}
for row, p in enumerate([.025, .005]):
    for col, d in enumerate([5, 7, 9]):
        ax = axes[row, col]
        for model, (color, marker, ls, fc) in styles.items():
            rr = sorted([r for r in rows if (r['model'], int(r['d']), float(r['p'])) == (model,d,p)],
                        key=lambda r: float(r['actual_alpha']))
            x,y,lo,hi = (np.array([float(r[k]) for r in rr]) for k in ['actual_alpha','P_L','low95','high95'])
            assert all(int(r['n']) > 0 for r in rr) and np.all(y > 0)
            ax.errorbar(x,y,yerr=[y-lo,hi-y],color=color,marker=marker,ls=ls,mfc=fc,mec='black',mew=.3,
                        lw=.9,ms=3.1,elinewidth=.55,capsize=1.3)
        ax.set(yscale='log',xlim=(.15,1.04),title=rf'$d={d},\ p={p:g}$')
        ax.set_xticks([.2,.4,.6,.8,1.])
        ax.yaxis.set_minor_locator(NullLocator())
        if row == 1: ax.set_xlabel(r'$\alpha$')
        if col == 0: ax.set_ylabel(r'$P_{\mathrm{L}}$')
        ax.text(-.23,1.06,'('+chr(97+3*row+col)+')',transform=ax.transAxes,fontsize=9)
labels = {'single':r'CNN baseline ($p_{\mathrm{train}}=0.025$)', 'film':r'FiLM, mixed-$p$ training'}
handles=[Line2D([],[],color=c,marker=m,ls=ls,mfc=fc,mec='black',mew=.3,ms=3.2,lw=.9,label=labels[k])
         for k,(c,m,ls,fc) in styles.items()]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.99),ncol=2,fontsize=8,
           frameon=True,fancybox=False,edgecolor='.5')
for ext in ['pdf','png']:
    fig.savefig(OUT / f'conditioning.{ext}', dpi=220, facecolor='white')
plt.close(fig)
