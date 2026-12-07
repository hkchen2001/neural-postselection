"""Update only Fig. 5's d=9, p=.005 single-p baseline from seven fixed-budget runs.

Read immutable archive members without extracting or executing bundled code.
Preserve the other five panels and all FiLM counts from the prior figure.
"""
from pathlib import Path
from io import BytesIO, StringIO
import csv
import hashlib
import json
import os
import tarfile

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/conditioning-exact-mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/private/tmp/conditioning-exact-cache')
import numpy as np
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
PRIOR = OUT.parent / 'appendices_be_20261102/conditioning_counts.csv'
ARCHIVE = ROOT / 'EA_partial_gap_estimation/single_p_baseline_exact_d9_p005_interim_7of20.tar.gz'
PREFIX = 'single_p_baseline_exact_d9_p005_interim_7of20/'
ALPHAS = np.array([1., .8, .6, .5, .4, .2])
BASE_CKPT = '20260828/models_st_p025/d9_st_attn.pt'
BASE_SHA = 'f3c458d5dec88f5a8a6fd87c4fb875ec5cd632c565f1f6630055e251bf2ce14e'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def cp(k, n, coverage=.95):
    tail = (1 - coverage) / 2
    return (0. if k == 0 else float(beta.ppf(tail, k, n-k+1)),
            1. if k == n else float(beta.ppf(1-tail, k+1, n-k)))


def write_csv(name, rows):
    with (OUT / name).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


original = list(csv.DictReader(PRIOR.open()))
verified_members = {}
run_metadata = []
pooled = {}
with tarfile.open(ARCHIVE) as archive:
    names = {m.name for m in archive if m.isfile()}
    manifest_name = PREFIX + 'repo/20261029/MANIFEST_baseline_exact.csv'
    manifest_raw = archive.extractfile(manifest_name).read()
    manifest = list(csv.DictReader(StringIO(manifest_raw.decode())))
    hashes = {Path(r['path']).name: r['sha256'] for r in manifest if r['sha256']}
    assert len(hashes) == sum(bool(r['sha256']) for r in manifest)
    verified_members[manifest_name] = digest(manifest_raw)

    def read_checked(name):
        raw = archive.extractfile(name).read()
        assert digest(raw) == hashes[Path(name).name], name
        verified_members[name] = digest(raw)
        return raw

    for model, fragment, expected_seeds in [
        ('single', '/20261029/MBQC_baseline_exact/eval/', set(range(10001, 10008))),
        ('film', '/20260922/MBQC/eval/', set(range(11, 28))),
    ]:
        selected = sorted(n for n in names if fragment in n and n.endswith('.npz'))
        assert len(selected) == len(expected_seeds)
        totals = {k: np.zeros(6, dtype=np.int64) for k in ['n_wrong', 'n_chains', 'n_accepted']}
        totals['n_blocks_seen'] = 0
        seeds = set()
        for name in selected:
            with np.load(BytesIO(read_checked(name)), allow_pickle=False) as z:
                md = json.loads(str(z['metadata_json'].item()))
                seed = md['seed']
                assert seed in expected_seeds and seed not in seeds
                seeds.add(seed)
                assert md['distance'] == 9 and md['p'] == md['q'] == md['p_readout'] == .005
                assert md['rounds'] == 90 and md['n_blocks_per_chain'] == 10
                assert md['block_visible_layers'] == 8 and md['scorer'] == 'nn'
                assert md['decoder'] == 'pymatching 2.4.0 from chain DEM'
                assert md['ckpt_input_variant'] == dict(drop_final_layer=True, drop_initial_layer=True, pf_bulk=False)
                assert md['tie_break'] is True and 'randomized tie-break' in md['tau_source']
                assert np.array_equal(z['acceptance_grid'], ALPHAS)
                assert np.all((z['tie_frac'] >= 0) & (z['tie_frac'] <= 1))
                nblocks = int(z['n_blocks_seen'])
                assert np.all(z['n_wrong'] >= 0) and np.all(z['n_wrong'] <= z['n_chains'])
                assert np.array_equal(z['n_chains'], z['n_accepted'] // 10)
                assert z['n_accepted'][0] == nblocks and np.all(np.diff(z['n_accepted']) <= 0)
                if model == 'single':
                    assert md['checkpoint'].endswith(BASE_CKPT) and nblocks == 500_000_000
                    sidecar = json.loads(read_checked(name.replace('.npz', '.provenance.json')))
                    assert sidecar['checkpoint_sha256'] == BASE_SHA
                    assert sidecar['checkpoint'] == md['checkpoint'] and sidecar['checkpoint_epoch'] == 4
                    assert sidecar['train_args']['arch'] == 'st_attn'
                    assert all('d9_p0.025_q0.025_ro0.025_ID' in s for s in sidecar['train_args']['data'])
                    env = sidecar['driver_env']
                    assert int(env['SEED']) == seed and env['TIE_BREAK'] == '1'
                    assert float(env['N_BLOCKS_TOTAL']) == 500_000_000 and float(env['N_CAL']) == 200_000
                    logname = PREFIX + f'scratch/20261029/MBQC_baseline_exact/logs/mbqcbx_d9_p005_{seed-10000}.txt'
                    log = read_checked(logname).decode()
                    assert 'Traceback' not in log and '=== done ===' in log
                    # Verify the archived production driver against every run's recorded hash.
                    driver = PREFIX + 'repo/20260831/MBQC/postselect_chain.py'
                    assert digest(read_checked(driver)) == sidecar['code_sha256']['20260831/MBQC/postselect_chain.py']
                else:
                    assert md['checkpoint'].endswith('20260922/models_film/d9_film.pt')
                    assert md['film_init_ckpt'].endswith(BASE_CKPT)
                    assert md['film_p_train'] == [.025, .02, .015, .01, .005]
                    assert md['film_bound_p'] == .005 and md['film_epoch'] == 3
                for k in ['n_wrong', 'n_chains', 'n_accepted']:
                    totals[k] += z[k]
                totals['n_blocks_seen'] += nblocks
                run_metadata.append(dict(member=name, metadata=md))
        assert seeds == expected_seeds
        totals['seeds'] = sorted(seeds)
        pooled[model] = totals

# The bundled FiLM files duplicate existing data; verify them, never append them.
for j, a in enumerate(ALPHAS):
    row = next(r for r in original if r['model'] == 'film' and int(r['d']) == 9
               and float(r['p']) == .005 and float(r['target_alpha']) == a)
    film = pooled['film']
    assert int(row['n']) == film['n_chains'][j] and int(row['w']) == film['n_wrong'][j]
    assert int(row['seeds']) == len(film['seeds'])
    assert np.isclose(float(row['actual_alpha']), film['n_accepted'][j] / film['n_blocks_seen'], rtol=1e-14)

old_cell = lambda r: r['model'] == 'single' and int(r['d']) == 9 and float(r['p']) == .005
removed = [r for r in original if old_cell(r)]
assert len(removed) == 5
rows = [r.copy() for r in original if not old_cell(r)]
for j, a in enumerate(ALPHAS):
    base = pooled['single']
    n, k = int(base['n_chains'][j]), int(base['n_wrong'][j])
    lo, hi = cp(k, n)
    rows.append(dict(model='single', d=9, p=.005, target_alpha=float(a),
                     actual_alpha=float(base['n_accepted'][j] / base['n_blocks_seen']),
                     n=n, w=k, seeds=7, P_L=k/n, low95=lo, high95=hi))
assert len(rows) == len(original) + 1
write_csv('conditioning_counts.csv', rows)
write_csv('superseded_baseline_counts.csv', removed)

comparison = []
for j, a in enumerate(ALPHAS):
    b, f = pooled['single'], pooled['film']
    bp, fp = b['n_wrong'][j]/b['n_chains'][j], f['n_wrong'][j]/f['n_chains'][j]
    # Bonferroni-combined 97.5% marginal intervals give conservative 95% ratio bounds.
    blo, bhi = cp(b['n_wrong'][j], b['n_chains'][j], .975)
    flo, fhi = cp(f['n_wrong'][j], f['n_chains'][j], .975)
    comparison.append(dict(nominal_acceptance=float(a),
        baseline_acceptance=float(b['n_accepted'][j]/b['n_blocks_seen']),
        film_acceptance=float(f['n_accepted'][j]/f['n_blocks_seen']),
        baseline_P_L=float(bp), film_P_L=float(fp), baseline_over_film=float(bp/fp),
        film_relative_reduction=float(1-fp/bp), ratio_low95=blo/fhi, ratio_high95=bhi/flo))
write_csv('d9_p005_comparison.csv', comparison)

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

audit = dict(archive=str(ARCHIVE.relative_to(ROOT)), archive_sha256=digest(ARCHIVE.read_bytes()),
    prior_counts=str(PRIOR.relative_to(ROOT)), prior_counts_sha256=digest(PRIOR.read_bytes()),
    status='interim: 7 of 20 planned fixed-budget baseline runs',
    baseline_seeds=pooled['single']['seeds'], baseline_proposed_chunks=pooled['single']['n_blocks_seen'],
    film_seeds_verified_not_added=pooled['film']['seeds'],
    excluded='smoke run and superseded non-randomized baseline; no pooling across acceptance conventions',
    intervals='95% Clopper-Pearson per point; conditional on trained checkpoint and calibration; no simultaneous claim across cuts',
    comparison_intervals='Conservative nominal 95% baseline/FiLM ratio bounds from 97.5% marginal intervals; near-matched measured acceptances, no interpolation',
    verified_archive_members=verified_members, metadata=run_metadata,
    generator_sha256=digest(Path(__file__).read_bytes()))
(OUT / 'provenance.json').write_text(json.dumps(audit, indent=2) + '\n')
print(json.dumps(dict(baseline_chunks=audit['baseline_proposed_chunks'],
                     baseline_seeds=audit['baseline_seeds'], comparison=comparison), indent=2))
