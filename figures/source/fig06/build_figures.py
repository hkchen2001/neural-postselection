"""Reproducible supplemental figures; immutable archives and integer tallies only.

Run from any directory: python3 manuscript/figures/candidates/appendices_be_20261102/build_figures.py
No source artwork or manuscript files are overwritten.
"""
from pathlib import Path
from io import BytesIO, StringIO
import csv
import sys
import hashlib
import json
import os
import re
import tarfile
from collections import defaultdict

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/appendices-be-mpl')
os.environ.setdefault('XDG_CACHE_HOME', '/private/tmp/appendices-be-cache')
import numpy as np
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
DATA = ROOT / 'EA_partial_gap_estimation'
CURRENT = ROOT / 'manuscript/figures/candidates/mbqc_topup_20261015/chain_counts.csv'
LATEST = ROOT / 'manuscript/figures/candidates/mbqc_gain_errors_20261026/chain_counts.csv'
PS = [.025, .02, .01, .005]
DS = [5, 7, 9]
ALPHAS = [1., .8, .6, .5, .4, .2]
sources = {}
metadata = []
chain = defaultdict(list)
iso = defaultdict(list)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def cp(w, n, coverage=.95):
    w, n = np.asarray(w), np.asarray(n)
    tail = (1 - coverage) / 2
    lo = np.where(w == 0, 0., beta.ppf(tail, w, n-w+1))
    hi = np.where(w == n, 1., beta.ppf(1-tail, w+1, n-w))
    return lo, hi


def save_csv(name, rows):
    with (OUT / name).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def savefig(fig, name):
    for ext in ['pdf', 'png']:
        fig.savefig(OUT / (name + '.' + ext), dpi=220, facecolor='white')
    plt.close(fig)


# Read only the relevant NPZ members; disallow pickle and check statistical units.
archive = DATA / 'paper_dataset.tar.gz'
sources[str(archive.relative_to(ROOT))] = digest(archive.read_bytes())
with tarfile.open(archive) as t:
    for member in t:
        name = member.name
        if not name.endswith('.npz'):
            continue
        is_chain = any('/' + date + '/MBQC/eval/' in name for date in ['20260910', '20260922'])
        is_iso = '/20260907/eval/' in name
        if not (is_chain or is_iso):
            continue
        data = t.extractfile(member).read()
        with np.load(BytesIO(data), allow_pickle=False) as z:
            md = json.loads(str(z['metadata_json'].item()))
            if is_chain:
                d, p = md['distance'], md['p']
                assert md['q'] == md['p_readout'] == p
                assert md['rounds'] == 10*d and md['n_blocks_per_chain'] == 10
                assert md['block_visible_layers'] == d-1
                assert md['ckpt_input_variant'] == dict(drop_final_layer=True, drop_initial_layer=True, pf_bulk=False)
                assert np.array_equal(z['acceptance_grid'], ALPHAS)
                model = 'perfect_single' if '/20260910/' in name else 'noisy_' + md['film_cond']
                if model.startswith('noisy_'):
                    assert md['film_p_train'] == [.025, .02, .015, .01, .005]
                    assert md['film_bound_p'] == p and md['film_epoch'] == 3
                    assert '/20260828/' in md['film_init_ckpt']
                entry = {k: z[k].copy() for k in ['n_wrong', 'n_chains', 'n_accepted', 'n_blocks_seen']}
                entry.update(seed=md['seed'], checkpoint=md['checkpoint'])
                chain[(model, d, p)].append(entry)
            else:
                d, p = md['distance'], md['eval_p']
                assert md['eval_q'] == p and md['eval_p_readout'] == 0
                assert md['drop_initial_layer'] and md['drop_final_layer'] and not md['pf_bulk']
                assert '/20260903/' in md['checkpoint']
                entry = {k: z[k].copy() for k in ['n_total', 'n_correct', 'n_kept', 'n_kept_correct', 'logit_thresholds']}
                entry.update(seed=md['stream_seed'], checkpoint=md['checkpoint'])
                iso[(d, p)].append(entry)
            sources[name] = digest(data)
            metadata.append(dict(member=name, metadata=md))


def pool_chain(key):
    rr = chain[key]
    assert len({r['seed'] for r in rr}) == len(rr)
    assert len({r['checkpoint'] for r in rr}) == 1
    return {k: sum(r[k] for r in rr) for k in ['n_wrong', 'n_chains', 'n_accepted', 'n_blocks_seen']}


# Reuse the manuscript's established main-data pooling without changing its counts.
current = list(csv.DictReader(CURRENT.open()))
sources[str(CURRENT.relative_to(ROOT))] = digest(CURRENT.read_bytes())
latest = list(csv.DictReader(LATEST.open()))
sources[str(LATEST.relative_to(ROOT))] = digest(LATEST.read_bytes())
def row_key(r):
    return r['method'], int(r['d']), float(r['p']), float(r['nominal_acceptance'])
updates = {row_key(r): r for r in latest}
assert len(updates) == 36 and all(k[2] == .005 for k in updates)
current = [updates.get(row_key(r), r) for r in current]

# The latest p=.005 streams replace the old stream totals, not an extra append.
topup = DATA / 'mbqc_p005_topup.tar.gz'
sources[str(topup.relative_to(ROOT))] = digest(topup.read_bytes())
top = {}
with tarfile.open(topup) as t:
    manifest_top = {}
    for line in t.extractfile('MANIFEST.txt').read().decode().splitlines():
        if line and not line.startswith('#'):
            name, size, sha = line.split('\t')
            manifest_top[name] = int(size), sha
    for member in t:
        if not member.name.endswith('.npz'):
            continue
        raw = t.extractfile(member).read()
        assert manifest_top[member.name] == (len(raw), digest(raw))
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            md = json.loads(str(z['metadata_json'].item()))
            method = 'nn' if md['scorer'] == 'nn' else 'pgs'
            d = md['distance']
            assert (method,d) in [('nn',9),('pgs',7),('pgs',9)]
            assert md['p'] == md['q'] == md['p_readout'] == .005
            assert md['rounds'] == 10*d and np.array_equal(z['acceptance_grid'], ALPHAS)
            if method == 'pgs':
                assert md['ckpt_input_variant']['method'] == 'recursive_shadow_estimation'
                assert md['ckpt_input_variant']['max_depth'] == 3
            pooled = top.setdefault((method,d),dict(n=np.zeros(6,dtype=np.int64),w=np.zeros(6,dtype=np.int64),seeds=set()))
            assert md['seed'] not in pooled['seeds']
            pooled['seeds'].add(md['seed'])
            pooled['n'] += z['n_chains']; pooled['w'] += z['n_wrong']
    for (method,d),z in top.items():
        for j,a in enumerate(ALPHAS):
            r=updates[(method,d,.005,a)]
            assert (int(r['n_chains']),int(r['n_wrong']),int(r['n_seeds'])) == (z['n'][j],z['w'][j],len(z['seeds']))
for r in current:
    for k in ['d', 'n_wrong', 'n_chains', 'n_blocks_seen', 'n_accepted', 'n_seeds']:
        r[k] = int(r[k])
    for k in ['p', 'nominal_acceptance', 'measured_acceptance', 'chain_ler', 'chain_low95', 'chain_high95']:
        r[k] = float(r[k])
    assert 0 <= r['n_wrong'] <= r['n_chains']
    assert np.isclose(r['chain_ler'], r['n_wrong']/r['n_chains'], rtol=1e-12)
    assert np.allclose(cp(r['n_wrong'], r['n_chains']), [r['chain_low95'], r['chain_high95']], rtol=1e-10)
    if r['method'] == 'nn':
        z = pool_chain(('noisy_film', r['d'], r['p']))
        j = ALPHAS.index(r['nominal_acceptance'])
        assert (z['n_wrong'][j], z['n_chains'][j]) == (r['n_wrong'], r['n_chains'])
        assert np.isclose(z['n_accepted'][j]/z['n_blocks_seen'], r['measured_acceptance'])
assert len(current) == 144

# Verify the later single-noise, noisy-readout archive's own manifest.
baseline = DATA / 'single_p_noisy_readout_baseline.tar.gz'
sources[str(baseline.relative_to(ROOT))] = digest(baseline.read_bytes())
comparison = []
with tarfile.open(baseline) as t:
    prefix = 'single_p_noisy_readout_baseline/'
    manifest = list(csv.DictReader(StringIO(t.extractfile(prefix+'file_manifest.csv').read().decode())))
    for item in manifest:
        raw = t.extractfile(prefix + item['archived_path']).read()
        assert len(raw) == int(item['bytes']) and digest(raw) == item['sha256']
    for member in t.getmembers():
        if '/20260831/MBQC/eval/' not in member.name or not member.name.endswith('.npz'):
            continue
        raw = t.extractfile(member).read()
        with np.load(BytesIO(raw), allow_pickle=False) as z:
            md = json.loads(str(z['metadata_json'].item()))
            d, p = md['distance'], md['p']
            assert md['q'] == md['p_readout'] == p and md['rounds'] == 10*d
            assert '/20260828/models_st_p025/' in md['checkpoint']
            assert np.array_equal(z['acceptance_grid'], [1., .8, .6, .4, .2])
            for j, a in enumerate(z['acceptance_grid']):
                comparison.append(dict(model='single', d=d, p=p, target_alpha=float(a),
                    actual_alpha=float(z['n_accepted'][j]/z['n_blocks_seen']),
                    n=int(z['n_chains'][j]), w=int(z['n_wrong'][j]), seeds=1))
            metadata.append(dict(member=member.name, metadata=md))
            sources[member.name] = digest(raw)
for model in ['film', 'head']:
    for d in DS:
        for p in PS:
            z = pool_chain(('noisy_'+model, d, p))
            for j, a in enumerate(ALPHAS):
                comparison.append(dict(model=model, d=d, p=p, target_alpha=a,
                    actual_alpha=float(z['n_accepted'][j]/z['n_blocks_seen']),
                    n=int(z['n_chains'][j]), w=int(z['n_wrong'][j]), seeds=len(chain[('noisy_'+model,d,p)])))
for r in comparison:
    lo, hi = cp(r['w'], r['n'])
    r.update(P_L=r['w']/r['n'], low95=float(lo), high95=float(hi))
save_csv('conditioning_counts.csv', comparison)
save_csv('full_mbqc_counts.csv', current)

plt.rcParams.update({'font.family':'serif', 'font.serif':['STIXGeneral'], 'mathtext.fontset':'stix',
    'font.size':8, 'axes.labelsize':9, 'axes.titlesize':9, 'axes.linewidth':.8,
    'xtick.labelsize':7.5, 'ytick.labelsize':7.5, 'xtick.direction':'in', 'ytick.direction':'in',
    'xtick.top':True, 'ytick.right':True, 'pdf.fonttype':42})

# B: FiLM versus the single-p CNN+attention baseline; retain head-only raw data.
fig, axes = plt.subplots(2,3,figsize=(7.1,4.7))
fig.subplots_adjust(left=.09, right=.99, bottom=.10, top=.86, hspace=.42, wspace=.38)
styles = {'single':('.4','s','--','white'), 'film':('#3178B8','o','-','#3178B8')}
for row, p in enumerate([.025,.005]):
    for col, d in enumerate(DS):
        ax = axes[row,col]
        for model,(color,marker,ls,fc) in styles.items():
            rr = sorted([r for r in comparison if (r['model'],r['d'],r['p'])==(model,d,p)],key=lambda r:r['actual_alpha'])
            x,y,lo,hi = (np.array([r[k] for r in rr]) for k in ['actual_alpha','P_L','low95','high95'])
            ax.errorbar(x,y,yerr=[y-lo,hi-y],color=color,marker=marker,ls=ls,mfc=fc,mec='black',mew=.3,
                lw=.9,ms=3.1,elinewidth=.55,capsize=1.3)
        ax.set(yscale='log',xlim=(.15,1.04), title=rf'$d={d},\ p={p:g}$')
        ax.set_xticks([.2,.4,.6,.8,1.])
        ax.yaxis.set_minor_locator(NullLocator())
        if row==1: ax.set_xlabel(r'Actual acceptance $\alpha$')
        if col==0: ax.set_ylabel(r'Memory error $P_{\mathrm{L}}$')
        ax.text(-.23,1.06,'('+chr(97+3*row+col)+')',transform=ax.transAxes,fontsize=9)
labels = {'single':r'CNN baseline ($p_{\mathrm{train}}=0.025$)', 'film':r'FiLM, mixed-$p$ training'}
handles=[Line2D([],[],color=c,marker=m,ls=ls,mfc=fc,mec='black',mew=.3,ms=3.2,lw=.9,label=labels[k]) for k,(c,m,ls,fc) in styles.items()]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.99),ncol=2,fontsize=8,frameon=True,fancybox=False,edgecolor='.5')
savefig(fig,'conditioning')
if '--conditioning-only' in sys.argv:
    print('Updated Fig. 5: FiLM and single-p CNN baseline only; other figures unchanged.')
    raise SystemExit(0)

# E: every available current NN and string-splitting cut, without low-count exclusions.
colors={1.:'.35',.8:'#148DCC',.6:'#37A58B',.5:'#E18B39',.4:'#9B72AF',.2:'#C74750'}
markers={1.:'D',.8:'o',.6:'v',.5:'s',.4:'P',.2:'^'}
fig,axes=plt.subplots(2,4,figsize=(7.1,4.8),sharex=True)
fig.subplots_adjust(left=.09,right=.99,bottom=.10,top=.84,hspace=.3,wspace=.30)
for col,p in enumerate(PS):
    subset=[r for r in current if r['p']==p]
    ymin=min(r['chain_low95'] for r in subset)*.65
    ymax=max(r['chain_high95'] for r in subset)*1.6
    for row,method in enumerate(['nn','pgs']):
        ax=axes[row,col]
        for a in ALPHAS:
            rr=sorted([r for r in subset if r['method']==method and r['nominal_acceptance']==a],key=lambda r:r['d'])
            assert len(rr)==3
            y,lo,hi=(np.array([r[k] for r in rr]) for k in ['chain_ler','chain_low95','chain_high95'])
            ax.errorbar(DS,y,yerr=[y-lo,hi-y],color=colors[a],marker=markers[a],ms=3,lw=.8,
                ls='--' if a==1 else '-',mfc='white' if a==1 else colors[a],mec='black',mew=.25,elinewidth=.5,capsize=1.1)
        ax.set(yscale='log',ylim=(ymin,ymax),xlim=(4.6,9.4),xticks=DS)
        ax.yaxis.set_minor_locator(NullLocator())
        if row==0:ax.set_title(rf'$p={p:g}$')
        if row==1:ax.set_xlabel(r'Code distance $d$')
        if col==0:ax.set_ylabel(('Neural' if row==0 else 'String splitting')+r': $P_{\mathrm{L}}$')
        ax.text(-.23,1.04,'('+chr(97+4*row+col)+')',transform=ax.transAxes,fontsize=9)
handles=[Line2D([],[],color=colors[a],marker=markers[a],ms=3,lw=.8,mfc='white' if a==1 else colors[a],mec='black',mew=.25,
    ls='--' if a==1 else '-',label=rf'$\alpha={a:g}$') for a in ALPHAS]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.99),ncol=3,fontsize=8,frameon=True,fancybox=False,edgecolor='.5')
savefig(fig,'full_scan')

# E transfer: the SAME older perfect-readout-trained checkpoint in both tasks.
# Plot isolated thresholds at their measured acceptances, no interpolation across ties.
# Export raw gains for traceability; build_transfer_readout.py transforms the chain errors for plotting.
transfer=[]
for d in DS:
    for p in PS:
        rr=iso[(d,p)]
        assert len({r['seed'] for r in rr})==len(rr)
        assert len({r['checkpoint'] for r in rr})==1
        assert all(np.array_equal(r['logit_thresholds'],rr[0]['logit_thresholds']) for r in rr)
        nt=sum(int(r['n_total']) for r in rr);nw=nt-sum(int(r['n_correct']) for r in rr)
        kept=sum(r['n_kept'] for r in rr);wrong=kept-sum(r['n_kept_correct'] for r in rr)
        ch=pool_chain(('perfect_single',d,p))
        assert rr[0]['checkpoint']==chain[('perfect_single',d,p)][0]['checkpoint']
        for task,n,w,alpha,base_n,base_w in [
            ('isolated',kept,wrong,kept/nt,nt,nw),
            ('chain',ch['n_chains'],ch['n_wrong'],ch['n_accepted']/ch['n_blocks_seen'],ch['n_chains'][0],ch['n_wrong'][0])]:
            for ni,wi,ai in zip(n,w,alpha):
                if ni==0:continue
                # Export the whole nonempty sweep, not only the plotted acceptance window.
                blo,bhi=cp(base_w,base_n,.975);slo,shi=cp(wi,ni,.975)
                gain=(base_w/base_n)/(wi/ni) if wi else None
                low=(blo/shi);high=(bhi/slo) if slo else None
                transfer.append(dict(task=task,d=d,p=p,alpha=float(ai),n=int(ni),w=int(wi),
                    base_n=int(base_n),base_w=int(base_w),gain=gain,low95=float(low),high95=None if high is None else float(high)))
save_csv('transfer_counts.csv',transfer)
# Apply the effective-chunk conversion and add the same-chain readout comparison.
import runpy
runpy.run_path(str(OUT / 'build_transfer_readout.py'), run_name='__main__')

# A compact count table for the current NN grid, and exact numbers for the prose.
table=[]
for p in PS:
    for d in DS:
        rows={r['nominal_acceptance']:r for r in current if (r['method'],r['d'],r['p'])==('nn',d,p)}
        r0,r5,r2=rows[1.],rows[.5],rows[.2]
        table.append(dict(p=p,d=d,n1=r0['n_chains'],w1=r0['n_wrong'],n50=r5['n_chains'],w50=r5['n_wrong'],
            n20=r2['n_chains'],w20=r2['n_wrong'],g50=r0['chain_ler']/r5['chain_ler'],g20=r0['chain_ler']/r2['chain_ler']))
save_csv('nn_count_summary.csv',table)
with (OUT/'nn_count_rows.tex').open('w') as f:
    for r in table:
        f.write(f"{r['p']:g} & {r['d']} & {r['n1']:,} & {r['w1']:,} & {r['n50']:,} & {r['w50']:,} & {r['n20']:,} & {r['w20']:,}" + r' \\' + '\n')

report=dict(inputs_sha256=sources, chain_files={str(k):len(v) for k,v in chain.items()},
    topup_files={str(k):len(v['seeds']) for k,v in top.items()},
    verified_baseline_manifest_files=len(manifest),current_rows=len(current), comparison_rows=len(comparison),
    processing='Pool unique seeds within model/d/p; direct full-memory LER; 95% Clopper-Pearson intervals. '
    'Raw transfer_counts.csv retains full-memory ratios; plotted transfer gains use the effective-chunk parity inverse. See transfer_readout_provenance.json. '
    'Isolated sweep uses measured acceptance at every nonempty threshold; no interpolation or low-count exclusions. '
    'Transfer figure shows .2<=alpha<=1 (chain tolerance .005), p=.025,.005; CSV retains all four p and all nonempty thresholds.',
    limitations='Counting intervals conditional on trained models/calibration; no training or calibration uncertainty or stopping-time correction. '
    'No matched-acceptance ratio for the single-p noisy-label baseline. FiLM/head have one checkpoint per condition. '
    'The transfer cohort has perfect-readout labels and differs from the main noisy-label model.',
    command='python3 '+str(Path(__file__).relative_to(ROOT)))
(OUT/'provenance.json').write_text(json.dumps(report,indent=2)+'\n')
(OUT/'source_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
print('Verified current NN counts against archive, baseline manifest, and all plotted intervals.')
print('Figures: conditioning.pdf, full_scan.pdf, transfer.pdf')
print('Count table:',json.dumps(table))
