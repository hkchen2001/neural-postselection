"""Fig. 7 effective-chunk gain and Fig. 8 readout-training comparison.

Run standalone after build_figures.py has exported transfer_counts.csv.
No interpolation, fitting, or discarded low-count cells. Archive inputs are read-only.
"""
from pathlib import Path
from io import BytesIO
from collections import defaultdict
import csv
import hashlib
import json
import os
import tarfile

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/appendices-be-mpl')
import numpy as np
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
ARCHIVE = ROOT / 'EA_partial_gap_estimation/paper_dataset.tar.gz'
DS = [5, 7, 9]
PS = [.025, .02, .01, .005]
ALPHAS = [1., .8, .6, .5, .4, .2]


def cp(w, n, coverage=.95):
    tail = (1-coverage)/2
    return (0. if w == 0 else float(beta.ppf(tail, w, n-w+1)),
            1. if w == n else float(beta.ppf(1-tail, w+1, n-w)))


def effective(p):
    assert 0 <= p < .5
    return float(-.5*np.expm1(np.log1p(-2*p)/10))


def save_csv(name, rows):
    with (OUT/name).open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def savefig(fig, name):
    for ext in ['pdf', 'png']:
        fig.savefig(OUT/(name+'.'+ext), dpi=220, facecolor='white')
    plt.close(fig)


plt.rcParams.update({'font.family':'serif', 'font.serif':['STIXGeneral'], 'mathtext.fontset':'stix',
    'font.size':8, 'axes.labelsize':9, 'axes.titlesize':9, 'axes.linewidth':.8,
    'xtick.labelsize':7.5, 'ytick.labelsize':7.5, 'xtick.direction':'in', 'ytick.direction':'in',
    'xtick.top':True, 'ytick.right':True, 'pdf.fonttype':42})

# Check the inverse parity mapping, including the rare-error limit.
for e in [1e-8, 1e-4, .01, .05]:
    p = -.5*np.expm1(10*np.log1p(-2*e))
    assert np.isclose(effective(p), e, rtol=1e-12)

transfer = []
with (OUT/'transfer_counts.csv').open() as f:
    for raw in csv.DictReader(f):
        r = {k: raw[k] for k in ['task']}
        r.update({k:int(raw[k]) for k in ['d','n','w','base_n','base_w']})
        r.update({k:float(raw[k]) for k in ['p','alpha']})
        b, s = r['base_w']/r['base_n'], r['w']/r['n']
        blo,bhi = cp(r['base_w'],r['base_n'],.975)
        slo,shi = cp(r['w'],r['n'],.975)
        transform = effective if r['task']=='chain' else float
        eb,es = transform(b),transform(s)
        r.update(baseline_error=b,selected_error=s,effective_baseline=eb,effective_selected=es,
            gain=eb/es if es else None,
            low95=transform(blo)/transform(shi),
            high95=transform(bhi)/transform(slo) if slo else None)
        # Numerator and denominator are identical for the no-selection point.
        if r['alpha']==1. and (r['base_n'],r['base_w'])==(r['n'],r['w']):
            r.update(gain=1.,low95=1.,high95=1.)
        transfer.append(r)
save_csv('transfer_effective_counts.csv', transfer)

fig,axes=plt.subplots(2,3,figsize=(7.1,4.7),sharex=True)
fig.subplots_adjust(left=.085,right=.99,bottom=.1,top=.88,hspace=.40,wspace=.29)
for row,p in enumerate([.025,.005]):
    for col,d in enumerate(DS):
        ax=axes[row,col]
        for task,color in [('isolated','#D88330'),('chain','#3178B8')]:
            pts=sorted([r for r in transfer if (r['task'],r['d'],r['p'])==(task,d,p)
                        and .195<=r['alpha']<=1],key=lambda r:r['alpha'])
            assert all(r['gain'] is not None and r['high95'] is not None for r in pts)
            x,y,lo,hi=(np.array([r[k] for r in pts]) for k in ['alpha','gain','low95','high95'])
            if task=='isolated':
                ax.scatter(x,y,s=8,color=color,marker='.',zorder=3)
            else:
                ax.errorbar(x,y,yerr=[y-lo,hi-y],color=color,marker='o',ms=3,lw=.85,
                    mec='black',mew=.3,elinewidth=.55,capsize=1.3)
        ax.axhline(1,color='.5',ls='--',lw=.6)
        ax.set(yscale='log',xlim=(.17,1.03),title=rf'$d={d},\ p={p:g}$')
        ax.set_xticks([.2,.4,.6,.8,1.]);ax.yaxis.set_minor_locator(NullLocator())
        if row==1:ax.set_xlabel(r'Actual acceptance $\alpha$')
        if col==0:ax.set_ylabel('Gain per chunk')
        ax.text(-.21,1.06,'('+chr(97+row*3+col)+')',transform=ax.transAxes,fontsize=9)
fig.legend(handles=[Line2D([],[],color='#D88330',marker='.',ls='none',label='Isolated chunk; perfect readout'),
    Line2D([],[],color='#3178B8',marker='o',ms=3,ls='-',label='Noisy memory; effective chunk gain')],
    loc='upper center',bbox_to_anchor=(.54,.99),ncol=2,fontsize=8,frameon=True,fancybox=False,edgecolor='.5')
savefig(fig,'transfer')

# Same downstream circuit; training label and initial checkpoint both differ.
pooled=defaultdict(list)
sources=[]
with tarfile.open(ARCHIVE) as t:
    for member in t:
        name=member.name
        if not name.endswith('.npz') or not any('/'+date+'/MBQC/eval/' in name for date in ['20260919','20260922']):
            continue
        raw=t.extractfile(member).read()
        with np.load(BytesIO(raw),allow_pickle=False) as z:
            md=json.loads(str(z['metadata_json'].item()))
            if md['film_cond']!='film':continue
            model='perfect_ro' if '/20260919/' in name else 'noisy_ro'
            assert md['q']==md['p_readout']==md['p']
            assert md['rounds']==10*md['distance'] and md['n_blocks_per_chain']==10
            assert md['block_visible_layers']==md['distance']-1
            assert md['ckpt_input_variant']==dict(drop_final_layer=True,drop_initial_layer=True,pf_bulk=False)
            assert md['film_epoch']==3 and md['film_p_train']==[.025,.02,.015,.01,.005]
            assert md['film_bound_p']==md['p'] and md['tie_break']
            assert md['decoder']=='pymatching 2.4.0 from chain DEM'
            assert ('/20260903/' if model=='perfect_ro' else '/20260828/') in md['film_init_ckpt']
            assert np.array_equal(z['acceptance_grid'],ALPHAS)
            r={k:z[k].copy() for k in ['n_wrong','n_chains','n_accepted','n_blocks_seen']}
            r.update(seed=md['seed'],checkpoint=md['checkpoint'])
            pooled[(model,md['distance'],md['p'])].append(r)
            sources.append(dict(member=name,sha256=hashlib.sha256(raw).hexdigest(),metadata=md))
readout=[]
for model in ['perfect_ro','noisy_ro']:
    for d in DS:
        for p in PS:
            rr=pooled[(model,d,p)]
            assert len({r['seed'] for r in rr})==len(rr)
            assert len({r['checkpoint'] for r in rr})==1
            z={k:sum(r[k] for r in rr) for k in ['n_wrong','n_chains','n_accepted','n_blocks_seen']}
            for j,a in enumerate(ALPHAS):
                w,n=int(z['n_wrong'][j]),int(z['n_chains'][j])
                lo,hi=cp(w,n)
                readout.append(dict(model=model,d=d,p=p,nominal_alpha=a,
                    alpha=float(z['n_accepted'][j]/z['n_blocks_seen']),n=n,w=w,P_L=w/n,
                    low95=lo,high95=hi,n_seeds=len(rr)))
save_csv('readout_training_counts.csv',readout)
# Verify the noisy-label arm is exactly the existing main-text FiLM cohort.
with (OUT/'full_mbqc_counts.csv').open() as f:
    current={(int(r['d']),float(r['p']),float(r['nominal_acceptance'])):r
             for r in csv.DictReader(f) if r['method']=='nn'}
for r in readout:
    if r['model']=='noisy_ro':
        c=current[(r['d'],r['p'],r['nominal_alpha'])]
        assert (r['n'],r['w'])==(int(c['n_chains']),int(c['n_wrong']))

fig,axes=plt.subplots(2,3,figsize=(7.1,4.7))
fig.subplots_adjust(left=.09,right=.99,bottom=.10,top=.87,hspace=.42,wspace=.38)
styles={'perfect_ro':('#D88330','s','--'),'noisy_ro':('#3178B8','o','-')}
for row,p in enumerate([.01,.005]):
    for col,d in enumerate(DS):
        ax=axes[row,col]
        for model,(color,marker,ls) in styles.items():
            pts=sorted([r for r in readout if (r['model'],r['d'],r['p'])==(model,d,p)],key=lambda r:r['alpha'])
            assert all(r['w']>0 for r in pts)
            x,y,lo,hi=(np.array([r[k] for r in pts]) for k in ['alpha','P_L','low95','high95'])
            ax.errorbar(x,y,yerr=[y-lo,hi-y],color=color,marker=marker,ls=ls,mec='black',mew=.3,
                mfc='white' if model=='perfect_ro' else color,lw=.9,ms=3.1,elinewidth=.55,capsize=1.3)
        ax.set(yscale='log',xlim=(.15,1.04),title=rf'$d={d},\ p={p:g}$')
        ax.set_xticks([.2,.4,.6,.8,1.]);ax.yaxis.set_minor_locator(NullLocator())
        if row==1:ax.set_xlabel(r'Actual acceptance $\alpha$')
        if col==0:ax.set_ylabel(r'Memory error $P_{\mathrm{L}}$')
        ax.text(-.23,1.06,'('+chr(97+3*row+col)+')',transform=ax.transAxes,fontsize=9)
fig.legend(handles=[Line2D([],[],color=c,marker=m,ls=ls,mfc='white' if k=='perfect_ro' else c,
    mec='black',mew=.3,ms=3.2,lw=.9,label=('Perfect-RO' if k=='perfect_ro' else 'Noisy-RO')+' training (FiLM)')
    for k,(c,m,ls) in styles.items()],loc='upper center',bbox_to_anchor=(.54,.99),ncol=2,
    fontsize=8,frameon=True,fancybox=False,edgecolor='.5')
savefig(fig,'readout_training')

(OUT/'transfer_readout_provenance.json').write_text(json.dumps(dict(
    archive=str(ARCHIVE.relative_to(ROOT)),archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
    transfer_source_sha256=hashlib.sha256((OUT/'transfer_counts.csv').read_bytes()).hexdigest(),sources=sources,
    transform='epsilon_eff(P) = -expm1(log1p(-2P)/10)/2; independent identical binary-flip reference model',
    intervals='Transfer: monotone-transform 97.5% marginal CP bounds then take opposite endpoint ratios; baseline gain is identically 1. Readout: 95% CP for raw memory error.',
    pooling='Distinct evaluation seeds within model/d/p. All four p and all six cuts exported; readout plot displays p=.01,.005. No interpolation or count exclusions.',
    limitations='Effective rate is not an observed local error probability. Readout arms also differ in initialization. Counting intervals exclude training/calibration/stopping uncertainty.',
    command='python3 '+str(Path(__file__).relative_to(ROOT))),indent=2)+'\n')
print('Verified inverse mapping, all readout metadata, unique seeds, and agreement with current FiLM counts.')
print('Updated transfer.pdf and readout_training.pdf; exported effective gains, raw counts, and provenance.')
