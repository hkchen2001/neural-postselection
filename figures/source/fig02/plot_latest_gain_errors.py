"""Latest p=.005 gains; overlay complete top-up streams, never append duplicates."""
from pathlib import Path
import ast
import csv
import hashlib
import io
import json
import tarfile

HERE = Path(__file__).resolve().parent
source = HERE / 'replot_mbqc_topup.py'
prefix = []
for node in ast.parse(source.read_text()).body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Tuple) and
            [getattr(x, 'id', '') for x in t.elts] == ['gain', 'ratios'] for t in node.targets):
        break
    prefix.append(node)
else:
    raise RuntimeError('Aggregation boundary not found')
ns = {'__file__': str(source), '__name__': '__data__'}
exec(compile(ast.Module(body=prefix, type_ignores=[]), str(source), 'exec'), ns)
np, plt, rows = ns['np'], ns['plt'], ns['rows']
get, ratio, cp, block = (ns[k] for k in ('get', 'ratio', 'cp', 'block'))
root = ns['ROOT']
topup = root / 'EA_partial_gap_estimation/mbqc_p005_topup.tar.gz'
assert hashlib.sha256(topup.read_bytes()).hexdigest() == 'e41051120fc96dd52c328b0163f34f261d2390dccb46c2eea2e42a1559ed1ccd'
pooled = {}
with tarfile.open(topup) as tar:
    manifest = {}
    for line in tar.extractfile('MANIFEST.txt').read().decode().splitlines():
        if line and not line.startswith('#'):
            name, size, digest = line.split('\t')
            manifest[name] = (int(size), digest)
    summary = list(csv.DictReader(io.StringIO(tar.extractfile('pooled_summary.csv').read().decode())))
    for member in tar:
        if not member.name.endswith('.npz'):
            continue
        raw = tar.extractfile(member).read()
        assert manifest[member.name] == (len(raw), hashlib.sha256(raw).hexdigest())
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            meta = json.loads(str(z['metadata_json']))
            method = 'nn' if meta['scorer'] == 'nn' else 'pgs'
            d = meta['distance']
            key = method, d
            assert key in [('nn', 9), ('pgs', 7), ('pgs', 9)]
            assert meta['p'] == meta['q'] == meta['p_readout'] == .005
            old = ns['streams'][method, d, .005][0]['meta']
            for field in ('decoder', 'construction', 'checkpoint', 'ckpt_input_variant', 'tau_source'):
                assert meta[field] == old[field], (key, field)
            assert np.array_equal(z['acceptance_grid'], ns['GRID'])
            r = pooled.setdefault(key, dict(n=np.zeros(6, dtype=np.int64), w=np.zeros(6, dtype=np.int64),
                a=np.zeros(6, dtype=np.int64), total=0, seeds=set(), unflushed=np.zeros(6, dtype=np.int64)))
            assert meta['seed'] not in r['seeds']
            r['seeds'].add(meta['seed'])
            n, w, a = [z[k].astype(np.int64) for k in ('n_chains', 'n_wrong', 'n_accepted')]
            assert np.all((0 <= w) & (w <= n)) and np.all(n <= a // 10)
            r['n'] += n; r['w'] += w; r['a'] += a
            r['total'] += int(z['n_blocks_seen'])
            r['unflushed'] += a // 10 - n
for (method, d), r in pooled.items():
    for j, cut in enumerate(ns['GRID']):
        row = get(method, d, .005, cut)
        n, w = int(r['n'][j]), int(r['w'][j])
        report = next(s for s in summary if int(s['distance']) == d and
            s['stream'].endswith('film' if method == 'nn' else 'pgs') and float(s['nominal_acceptance']) == cut)
        assert (n, w, len(r['seeds'])) == (int(report['chains']), int(report['wrong_chains']), int(report['n_tallies']))
        lo, hi = cp(w, n)
        row.update(n_chains=n, n_wrong=w, chain_ler=w/n, chain_low95=lo, chain_high95=hi,
            block_error=float(block(w/n)), block_low95=float(block(lo)), block_high95=float(block(hi)),
            n_blocks_seen=r['total'], n_accepted=int(r['a'][j]), measured_acceptance=r['a'][j]/r['total'],
            n_seeds=len(r['seeds']), unflushed_chains=int(r['unflushed'][j]),
            seeds=';'.join(map(str, sorted(r['seeds']))))
assert get('pgs', 9, .005, .2)['n_wrong'] == 32
out = root / 'manuscript/figures/candidates/mbqc_gain_errors_20261026'
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'serif', 'font.serif':['STIXGeneral'], 'mathtext.fontset':'stix',
    'font.size':9, 'axes.labelsize':11, 'axes.linewidth':.8, 'xtick.labelsize':9,
    'ytick.labelsize':9, 'xtick.direction':'in', 'ytick.direction':'in', 'xtick.top':True,
    'ytick.right':True, 'pdf.fonttype':42, 'svg.fonttype':'none'})
values = []
def plot_error(ax, x, rs, **kwargs):
    v, lo, hi = np.asarray(rs).T
    ax.errorbar(x, v, yerr=[v-lo, hi-v], capsize=3, elinewidth=.85,
                linewidth=1, markersize=4, markeredgecolor='black', markeredgewidth=.4, **kwargs)

def draw_gain(ax):
    for method, color, marker, label in [('nn','#149BFF','o','NN'), ('pgs','#FF4B3E','^','String splitting')]:
        for cut, ls in [(.5, '-'), (.2, '--')]:
            rs = [ratio(get(method,d,.005,1.), get(method,d,.005,cut)) for d in (5,7,9)]
            plot_error(ax, [5,7,9], rs, color=color, marker=marker, linestyle=ls,
                       label=f'{label}, {cut:.0%}')
            for d, (v, lo, hi) in zip((5,7,9), rs):
                values.append(dict(kind='baseline/selected', method=method, d=d, acceptance=cut, gain=v, low95=lo, high95=hi))
    ax.set(xlabel='Code distance $d$', ylabel=r'Gain $P_{\mathrm{L}}(1)/P_{\mathrm{L}}(a)$',
           xlim=(4.7,9.3), ylim=(0,65), xticks=[5,7,9])
    ax.legend(loc='upper left', frameon=True, fancybox=False, edgecolor='black', fontsize=8)

def draw_ratio(ax):
    cuts = [.2,.4,.5,.6,.8]
    for d, color, marker in [(5,'#149BFF','o'),(7,'#FF8A3D','s'),(9,'#FF4B3E','^')]:
        rs = [ratio(get('pgs',d,.005,a), get('nn',d,.005,a)) for a in cuts]
        plot_error(ax, np.asarray(cuts)*100, rs, color=color, marker=marker, label=f'$d={d}$')
        for a, (v, lo, hi) in zip(cuts, rs):
            values.append(dict(kind='SS/NN', method='comparison', d=d, acceptance=a, gain=v, low95=lo, high95=hi))
    ax.axhline(1, color='.45', linestyle='--', linewidth=.8)
    ax.set(xlabel='Block acceptance (%)', ylabel=r'$P_{\mathrm{L}}^{\mathrm{SS}}/P_{\mathrm{L}}^{\mathrm{NN}}$',
           xlim=(15,85), ylim=(0,7), xticks=[20,40,50,60,80])
    ax.legend(loc='upper right', frameon=True, fancybox=False, edgecolor='black')

for name, draw in [('gain_vs_distance', draw_gain), ('ss_vs_nn_gain', draw_ratio)]:
    fig, ax = plt.subplots(figsize=(4.1,3.65))
    fig.subplots_adjust(left=.18, right=.96, bottom=.18, top=.88)
    draw(ax)
    ax.set_title(r'$p=q=p_{\mathrm{readout}}=0.005$; conservative 95% intervals', fontsize=9, pad=10)
    for ext in ('png','pdf','svg'):
        fig.savefig(out/f'{name}.{ext}', dpi=300)
    plt.close(fig)
with (out/'gain_values.csv').open('w') as f:
    writer=csv.DictWriter(f, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
with (out/'chain_counts.csv').open('w') as f:
    selected=[r for r in rows if r['p']==.005]
    writer=csv.DictWriter(f, fieldnames=list(selected[0])); writer.writeheader(); writer.writerows(selected)
(out/'provenance.json').write_text(json.dumps(dict(
    source_archives={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ns['ARCHIVE'], topup)},
    overlay='Replace complete (pgs,d7), (pgs,d9), (nn,d9) p=.005 streams with independently repooled top-up; no double counting.',
    verified_topup_tallies={str(k):len(r['seeds']) for k,r in pooled.items()},
    intervals='Conservative nominal 95% ratio bounds: divide opposing endpoints of 97.5% Clopper-Pearson marginal intervals (Bonferroni). Assumes binomial chain counts; does not require independence between the two rates. Not simultaneous across plotted points; not sequential-stopping adjusted.',
    notes='Full 10-block chain LER. Own-method unselected baseline. Acceptance cuts share samples, not independent replicates. Connecting lines are guides only. Does not include training/calibration variation or resolve scorer implementation audit. Original accepted figures untouched.',
    command='python manuscript/figures/scripts/plot_latest_gain_errors.py'), indent=2)+'\n')
for r in values:
    if r['kind']=='SS/NN' and r['d']==9:
        print(r)
print(out)
