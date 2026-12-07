"""Repool the current paper archive and reuse the accepted MBQC drawing functions.

Run: python3 manuscript/figures/scripts/replot_mbqc_topup.py
Only writes a dated candidate; accepted figures and source archives stay intact.
"""
from pathlib import Path
import ast
import collections
import csv
import hashlib
import io
import json
import os
import types
import tarfile

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/figure1-mpl')
import numpy as np
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = Path(__file__).parent
ARCHIVE = ROOT/'EA_partial_gap_estimation/paper_dataset.tar.gz'
OLD = ROOT/'manuscript/figures/accepted/mbqc_main'
OUT = ROOT/'manuscript/figures/candidates/mbqc_topup_20261015'
GRID = np.array([1., .8, .6, .5, .4, .2])
PS = [.005, .01, .02, .025]
streams = collections.defaultdict(list)
capacity = collections.defaultdict(list)
sources, identities = [], {}

def cp(w, n, alpha=.05):
    return (0. if w == 0 else beta.ppf(alpha/2, w, n-w+1),
            1. if w == n else beta.ppf(1-alpha/2, w+1, n-w))

def ratio(a, b):
    al, ah = cp(a['n_wrong'], a['n_chains'], .025)
    bl, bh = cp(b['n_wrong'], b['n_chains'], .025)
    return a['chain_ler']/b['chain_ler'], al/bh, ah/bl

def block(e):
    return -np.expm1(np.log1p(-np.asarray(e))/10)

with tarfile.open(ARCHIVE) as tar:
    manifest = {r['path']: r for r in csv.DictReader(
        io.StringIO(tar.extractfile('paper_dataset/MANIFEST.tsv').read().decode()), delimiter='\t')}
    for member in tar:
        name = member.name
        method = None
        if '/20260922/MBQC/eval/' in name and '_film_chain_' in name:
            method = 'nn'
        elif any('/'+d+'/MBQC/eval/' in name for d in ('20260929', '20261006')) and '_pgs_chain_' in name:
            method = 'pgs'
        is_cc = '/code-capacity-benchmark/test/' in name and '_p0.005_' in name
        if not name.endswith('.npz') or (method is None and not is_cc):
            continue
        raw = tar.extractfile(member).read()
        sha = hashlib.sha256(raw).hexdigest()
        entry = manifest[name.removeprefix('paper_dataset/')]
        assert entry['sha256'] == sha and int(entry['bytes']) == len(raw), name
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            meta = json.loads(str(z['metadata_json']))
            if is_cc:
                d, n, w, seed = (int(z[k]) for k in ('d', 'n_shots', 'n_wrong', 'seed'))
                assert float(z['p']) == meta['p'] == .005 and meta['d'] == d
                assert 'unrotated_memory_z rounds=1 + X_ERROR(p)' in meta['circuit']
                assert 0 < w < n and seed not in [r['seed'] for r in capacity[d]]
                capacity[d].append(dict(n=n, w=w, seed=seed))
            else:
                d, p, seed = meta['distance'], meta['p'], meta['seed']
                assert d in (5, 7, 9) and p in PS and meta['q'] == meta['p_readout'] == p
                assert meta['rounds'] == 10*d and meta['n_blocks_per_chain'] == 10
                assert meta['block_visible_layers'] == d-1 and meta['tie_break']
                v = meta['ckpt_input_variant']
                assert v['drop_final_layer'] and v['drop_initial_layer'] and not v['pf_bulk']
                if method == 'nn':
                    assert meta['scorer'] == 'nn' and meta['film_cond'] == 'film'
                    assert meta['film_bound_p'] == p and p in meta['film_p_train']
                    assert '/20260922/models_film/' in meta['checkpoint']
                else:
                    assert meta['scorer'] == 'pg' and v['method'] == 'recursive_shadow_estimation'
                    assert v['max_depth'] == 3 and v['hidden_layers'] == [0, d]
                assert np.array_equal(z['acceptance_grid'], GRID)
                n, w, a = [z[k].astype(np.int64) for k in ('n_chains', 'n_wrong', 'n_accepted')]
                total = int(z['n_blocks_seen'])
                assert n.shape == w.shape == a.shape == (6,)
                assert np.all((0 <= w) & (w <= n)) and np.all(n <= a//10)
                assert np.all(np.diff(a) <= 0) and a[0] == total
                identity = (method, d, p, seed)
                assert identity not in identities, ('duplicate seed', identity)
                identities[identity] = sha
                streams[method, d, p].append(dict(n=n, w=w, a=a, total=total, seed=seed, meta=meta))
            sources.append(dict(member=name, sha256=sha, bytes=len(raw)))

assert set(streams) == {(m, d, p) for m in ('nn', 'pgs') for d in (5, 7, 9) for p in PS}
rows = []
for (method, d, p), records in sorted(streams.items()):
    meta = records[0]['meta']
    for key in ('decoder', 'construction', 'checkpoint', 'ckpt_input_variant', 'tau_source'):
        assert all(r['meta'][key] == meta[key] for r in records), (method, d, p, key)
    n, w, a = [sum(r[k] for r in records) for k in ('n', 'w', 'a')]
    total = sum(r['total'] for r in records)
    assert np.max(np.abs(a/total-GRID)) < .005
    for j, cut in enumerate(GRID):
        lo, hi = cp(w[j], n[j]); e = w[j]/n[j]
        rows.append(dict(method=method, d=d, p=p, nominal_acceptance=cut,
            measured_acceptance=a[j]/total, n_chains=int(n[j]), n_wrong=int(w[j]),
            chain_ler=e, chain_low95=lo, chain_high95=hi,
            block_error=float(block(e)), block_low95=float(block(lo)), block_high95=float(block(hi)),
            n_blocks_seen=total, n_accepted=int(a[j]), n_seeds=len(records),
            unflushed_chains=int(sum(r['a'][j]//10-r['n'][j] for r in records)),
            seeds=';'.join(str(r['seed']) for r in sorted(records, key=lambda r:r['seed']))))
for d in (5, 7, 9):
    for p in PS:
        a, b = (streams[m, d, p][0]['meta'] for m in ('nn', 'pgs'))
        for key in ('decoder', 'construction', 'rounds', 'n_blocks_per_chain', 'block_visible_layers', 'p', 'q', 'p_readout'):
            assert a[key] == b[key], (d, p, key)

def get(method, d, p, cut):
    return next(r for r in rows if (r['method'], r['d'], r['p'], r['nominal_acceptance']) == (method, d, p, cut))

gain, ratios = [], []
for d in (5, 7, 9):
    for p in PS:
        r = get('nn', d, p, .5)
        v, lo, hi = ratio(get('nn', d, p, 1.), r)
        gain.append(dict(d=d, p=p, gain=v, gain_low95_conservative=lo, gain_high95_conservative=hi))
        v, lo, hi = ratio(get('pgs', d, p, .5), r)
        ratios.append(dict(d=d, p=p, value=v, low95=lo, high95=hi))
cc_rows = []
for d, rs in sorted(capacity.items()):
    n, w = sum(r['n'] for r in rs), sum(r['w'] for r in rs)
    lo, hi = cp(w, n)
    cc_rows.append(dict(d=d, p=.005, n_shots=n, n_wrong=w, ler=w/n, low95=lo, high95=hi))
assert set(capacity) == {5, 7, 9}

# Reuse only function definitions from the accepted generators, not their
# top-level data loads or writes. This preserves their precise visual layout.
def drawing_namespace(filename, names, values):
    path = SCRIPTS/filename
    tree = ast.parse(path.read_text())
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in selected} == set(names)
    ns = dict(globals()); ns.update(values)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), 'exec'), ns)
    return ns

plt.rcParams.update({'font.family':'serif', 'font.serif':['STIXGeneral'], 'mathtext.fontset':'stix',
    'font.size':8, 'axes.labelsize':9, 'axes.linewidth':.75, 'xtick.labelsize':7.5,
    'ytick.labelsize':7.5, 'xtick.direction':'in', 'ytick.direction':'in', 'xtick.top':True,
    'ytick.right':True, 'pdf.fonttype':42, 'svg.fonttype':'none'})
ac = drawing_namespace('plot_mbqc_three_panels.py', ['style','legend','err','draw_a','draw_c'],
    dict(counts=[r for r in rows if r['p'] == .005], gain=gain, cc_rows=cc_rows,
         PCOL={.005:'#149BFF',.01:'#FF8A3D',.02:'#FF4B3E',.025:'#22A890'},
         PMARK={.005:'o',.01:'s',.02:'^',.025:'D'}))
b = drawing_namespace('plot_mbqc_density_trials.py',
    ['style','handles','methods','legend','err','paxis','absolute','ratio_plot','inset_draft'],
    dict(DS=[5,7,9], C={5:'#149BFF',7:'#FF8A3D',9:'#FF4B3E'}, M={5:'o',7:'s',9:'^'},
         ratios=ratios, args=types.SimpleNamespace(upper_left_legend=True, clean_inset=True)))
panels = [('a_gain_vs_distance', lambda fig, ax: ac['draw_a'](ax)),
          ('b_nn_vs_pgs', b['inset_draft']),
          ('c_code_capacity', lambda fig, ax: ac['draw_c'](ax))]
OUT.mkdir(parents=True, exist_ok=True)
for name, draw in panels:
    fig = plt.figure(figsize=(3.375,3.375), facecolor='white')
    ax = fig.add_axes([.18,.16,.75,.75]); draw(fig, ax)
    fig.canvas.draw()
    for ext in ('png','pdf','svg'):
        fig.savefig(OUT/f'{name}.{ext}', dpi=300, facecolor='white')
    plt.close(fig)
fig = plt.figure(figsize=(10.65,3.5), facecolor='white')
for i, (name, draw) in enumerate(panels):
    ax = fig.add_axes([(i*3.55+.18*3.375)/10.65, .16*3.375/3.5, .75*3.375/10.65, .75*3.375/3.5])
    draw(fig, ax)
    fig.text((i*3.55+.13)/10.65, .915, f'({chr(97+i)})', fontsize=9, va='top')
for ext in ('png','pdf'):
    fig.savefig(OUT/f'three_panel_preview.{ext}', dpi=240, facecolor='white')
plt.close(fig)

def write_csv(name, data):
    with (OUT/name).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

write_csv('chain_counts.csv', rows)
write_csv('a_gain_values.csv', gain)
write_csv('b_inset_ratio_values.csv', ratios)
write_csv('code_capacity_counts.csv', cc_rows)
changes = []
with (OLD/'chain_counts.csv').open() as f:
    for old in csv.DictReader(f):
        r = get(old['method'], int(old['d']), float(old['p']), float(old['nominal_acceptance']))
        if (int(old['n_wrong']), int(old['n_chains'])) != (r['n_wrong'], r['n_chains']):
            changes.append(dict(method=r['method'], d=r['d'], p=r['p'], acceptance=r['nominal_acceptance'],
                old_wrong=int(old['n_wrong']), old_chains=int(old['n_chains']),
                new_wrong=r['n_wrong'], new_chains=r['n_chains']))
write_csv('changed_counts.csv', changes)
(OUT/'provenance.json').write_text(json.dumps(dict(
    archive=str(ARCHIVE), archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
    sources=sources, rendering_sources={p:hashlib.sha256((SCRIPTS/p).read_bytes()).hexdigest()
        for p in ('plot_mbqc_three_panels.py','plot_mbqc_density_trials.py')},
    extra_archive_used=False), indent=2)+'\n')
(OUT/'README.txt').write_text('''MBQC updated-data candidate, 2026-10-15
Run: python3 manuscript/figures/scripts/replot_mbqc_topup.py
Reads the current paper_dataset.tar.gz only. Does not append the older
pgs_d9_p005_chain archive, which overlaps the refreshed paper dataset.
Every used NPZ is checked against MANIFEST.tsv; seeds are unique within
each method/distance/noise stream. Pool integer counts, never average LERs.
Partial tallies are retained using saved decoded-chain denominators, not
accepted-block counts. Potential unflushed chains are recorded separately.
Frozen task, scorer, checkpoint, hidden layers and acceptance grids checked.

A: NN gain at 50% acceptance versus distance, four physical noise rates.
B: Full-chain LER versus p=q=p_readout, d=5,7,9, NN and string splitting
at 50% block acceptance. Inset is LER(SS)/LER(NN).
C: Effective per-block error 1-(1-LER_chain)^(1/10) versus distance at
p=.005, NN at 100%,50%,20%, plus measured code capacity. This convention
does not assert independent block failures; code capacity is a different
perfect-measurement noise model, not a rigorous lower bound for the chain.
Intervals: 95% Clopper-Pearson for rates; conservative ratio intervals from
97.5% marginal intervals. No smoothing, fitting, exclusions or interpolation.
Connecting lines guide the eye. Calibration/training variation is not included.
Numerical estimates changed through top-up pooling; rendering functions,
normalizations and uncertainty prescriptions match the accepted panels.
Accepted files remain unchanged. changed_counts.csv records old/new counts.
The archive does not establish cluster job completion; no jobs were submitted.
''')
for method, d in [('pgs',7),('nn',9),('pgs',9)]:
    r = get(method, d, .005, .2)
    print(method, d, '20%:', r['n_wrong'], '/', r['n_chains'], 'unflushed', r['unflushed_chains'])
print('changed streams:', sorted({(r['method'], r['d'], r['p']) for r in changes}))
print('50% SS/NN:', [(r['d'],r['value'],r['low95'],r['high95']) for r in ratios if r['p']==.005])
print(OUT)
