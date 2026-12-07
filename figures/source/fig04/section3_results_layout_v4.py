"""Three-panel layout candidate; Bell-preparation artwork is still pending.

Retains gain estimates; reconstructs p=q=.1 signed histograms from cumulative
counts. Keeps log gain axes and adds the no-gain reference g=1.
"""
from pathlib import Path
import os, csv, json, hashlib, tarfile, io
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/section3-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'manuscript/figures/candidates'
OUT = BASE / 'section3_results_layout_v7_base'
OUT.mkdir(parents=True, exist_ok=True)
gain_source = BASE / 'gain_assembly_v1/plotted_values.csv'
hist_source = ROOT / 'EA_partial_gap_estimation/paper_dataset.tar.gz'
with gain_source.open() as f:
    rows = [r for r in csv.DictReader(f) if r['panel']=='a' and float(r['acceptance'])==.5]
for r in rows:
    for key in ['p', 'd', 'gain', 'low95', 'high95']:
        r[key] = float(r[key])
hist={}; distribution_audit=[]
with tarfile.open(hist_source) as tar:
    for d in [5,7,9]:
        name=f'paper_dataset/B/20260704/results/d{d}_online_postsel.npz'
        raw=tar.extractfile(name).read()
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            threshold=z['logit_thresholds'].astype(float)
            k=z['n_kept'].astype(np.int64)
            correct=z['n_kept_correct'].astype(np.int64)
            n=int(z['n_total']); nc=int(z['n_correct'])
            meta=json.loads(str(z['metadata_json']))
        zero=int(np.argmin(abs(threshold)))
        assert threshold[zero]==0 and k[zero]==n and correct[zero]==nc
        assert k[-1]==0 and correct[-1]==0
        assert np.all(np.diff(k)<=0) and np.all(np.diff(correct)<=0)
        # Pair native 0.1 bins into ~0.2 bins; keep actual float32 cut edges.
        pos=threshold[zero::2]
        c=-np.diff(correct[zero::2])
        w=-np.diff((k-correct)[zero::2])
        assert c.sum()==nc and w.sum()==n-nc and np.all(c>=0) and np.all(w>=0)
        edges=np.concatenate([-pos[:0:-1],pos])
        counts=np.concatenate([w[::-1],c])
        density=counts/(n*np.diff(edges))
        assert counts.sum()==n and np.isclose(np.dot(density,np.diff(edges)),1)
        hist[f'd{d}_counts']=counts
        hist[f'd{d}_raw_density']=density
        hist[f'd{d}_display_density']=np.where(counts>0,density,np.nan)
        distribution_audit.append(dict(d=d,samples=n,correct=nc,
            source=name,sha256=hashlib.sha256(raw).hexdigest(),metadata=meta,
            integral=float(np.dot(density,np.diff(edges))),
            negative_raw_logits=0,omitted_mass=0))
hist['bin_edges']=edges
centers=(edges[:-1]+edges[1:])/2
np.savez(OUT/'histograms_p01.npz',**hist)

plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],
    'mathtext.fontset':'stix','font.size':8,'axes.labelsize':8.5,
    'axes.linewidth':.7,'xtick.labelsize':7,'ytick.labelsize':7,
    'xtick.direction':'in','ytick.direction':'in','xtick.top':True,
    'ytick.right':True,'pdf.fonttype':42,'svg.fonttype':'none'})
W,H=7.1,2.85
fig=plt.figure(figsize=(W,H),facecolor='white')
def axes(x,y,w,h): return fig.add_axes([x/W,y/H,w/W,h/H])
def label(x,y,s,**kwargs): return fig.text(x/W,y/H,s,**kwargs)
label(.02,2.66,'(a)',fontsize=10)
label(2.40,2.66,'(b)',fontsize=10)
label(4.87,2.66,'(c)',fontsize=10)

# Deliberate placeholder, not a substitute for the requested circuit artwork.
a=axes(.05,.38,2.10,2.10); a.axis('off')
a.add_patch(Rectangle((.02,.02),.96,.96,transform=a.transAxes,
                     fill=False,edgecolor='.65',lw=.7,ls=(0,(4,3))))
a.text(.5,.57,'Bell-pair preparation circuit',ha='center',va='center',fontsize=9)
a.text(.5,.43,'Original artwork to be inserted',ha='center',va='center',
       fontsize=8,color='.45')

pc={.10:'#347FA3',.06:'#328573',.04:'#B88428',.02:'#AE5270'}
pm={.10:'o',.06:'s',.04:'^',.02:'D'}
dc={5:'#149BFF',7:'#FF8A3D',9:'#FF4B3E'}
dm={5:'o',7:'s',9:'^'}
b1=axes(2.76,1.67,1.86,.79)
b2=axes(2.76,.38,1.86,.79)
def errors(ax,rr,x,color,marker,name):
    xx=np.array([r[x] for r in rr]); g=np.array([r['gain'] for r in rr])
    lo=np.array([r['low95'] for r in rr]); hi=np.array([r['high95'] for r in rr])
    ax.errorbar(xx,g,yerr=[g-lo,hi-g],color=color,lw=.85,
                marker=marker,ms=3,mec='black',mew=.3,capsize=1.6,
                elinewidth=.6,label=name)
for p in [.10,.06,.04,.02]:
    rr=sorted([r for r in rows if r['p']==p and r['displayed']=='True'],key=lambda r:r['d'])
    errors(b1,rr,'d',pc[p],pm[p],f'{p:.2f}')
for d in [5,7,9]:
    rr=sorted([r for r in rows if r['d']==d],key=lambda r:r['p'])
    errors(b2,rr,'p',dc[d],dm[d],str(d))
for ax in [b1,b2]:
    ax.set(yscale='log',ylim=(.8,100),ylabel=r'$g$')
    ax.axhline(1,color='black',ls=(0,(4,3)),lw=.8,zorder=1)
    ax.yaxis.set_major_locator(FixedLocator([1,2,10,50]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(which='major',length=2.6,width=.6)
    ax.tick_params(which='minor',length=1.5,width=.45)
b1.set(xlim=(4.65,11.35),xticks=[5,7,9,11],xlabel=r'$d$')
b2.set(xlim=(.014,.106),xticks=[.02,.06,.10],xlabel=r'$p=q$')
b1.xaxis.labelpad=0; b2.xaxis.labelpad=1
b1.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=4,fontsize=6.1,
          frameon=False,handlelength=.95,
          columnspacing=.55,labelspacing=.15,borderpad=.1,borderaxespad=0)
b2.legend(loc='upper right',ncol=3,title=r'$d$',fontsize=6.4,
          title_fontsize=6.6,frameon=False,handlelength=1.1,
          columnspacing=.6,labelspacing=.1,borderpad=.1)
label(3.69,1.30,r'$\alpha=50\%$',ha='center',fontsize=7.5)

c=axes(5.27,.38,1.76,2.08)
for d in [5,7,9]:
    v=hist[f'd{d}_display_density']
    c.plot(centers,v,color=dc[d],marker=dm[d],ms=1.8,mec='black',
           mew=.15,lw=.8,label=rf'$d={d}$')
c.axvline(0,color='.65',lw=.5,ls=(0,(3,3)),zorder=0)
c.set(xlim=(-7,7),ylim=(3e-7,1),yscale='log',
      xticks=[-6,-3,0,3,6],xlabel=r'$\tilde f_\theta$',ylabel=r'$P(\tilde f_\theta)$')
c.tick_params(which='major',length=2.6,width=.6)
c.tick_params(which='minor',length=1.5,width=.45)
c.text(.04,.97,r'$p=q=0.1$',
       transform=c.transAxes,va='top',fontsize=7)
leg=c.legend(loc='lower right',fontsize=7,frameon=True,fancybox=False,
             edgecolor='.4',framealpha=1,labelspacing=.25,handlelength=1.4)
leg.get_frame().set_linewidth(.5)
for ext in ['pdf','svg','png']:
    fig.savefig(OUT/f'section3_results.{ext}',dpi=300)
plt.close(fig)
manifest={'status':'Layout candidate; Bell-preparation circuit artwork pending',
    'acceptance':.5,'gain_source':str(gain_source.relative_to(ROOT)),
    'histogram_source':str(hist_source.relative_to(ROOT)),
    'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [gain_source,hist_source]},
    'changes':'Gains unchanged; added g=1 reference on log axes. Distribution replaced with matching p=q=.1 counts; no smoothing or fit.',
    'gain_processing':'Existing selected-LER interpolation and approximate 95% counting intervals retained.',
    'gain_display':'Upper: prior d=11,p=.02 exclusion retained. Lower: d=5,7,9 only.',
    'distribution_processing':'Differences of cumulative counts; combine pairs of native 0.1 bins. Sign assigned from correctness; all raw logits nonnegative. No smoothing or positive-bin exclusions. Zeros break lines on log axes.',
    'distribution_audit':distribution_audit,
    'normalization':'Each raw histogram integrates to one.'}
(OUT/'audit.json').write_text(json.dumps(manifest,indent=2)+'\n')
(OUT/'README.txt').write_text('''SECTION 3 RESULTS: THREE-PANEL LAYOUT CANDIDATE

(a) Placeholder for the original Bell-pair preparation circuit, not the
    visible/hidden-layer schematic intended for the mechanism figure.
(b) Existing gain estimates at alpha=50%, reorganized as g(d) above and g(p)
    below. No fit or scaling exponent is inferred. All selectors trained
    at p=q=0.10; lower-noise results use the same checkpoints.
(c) p=q=.10 signed-logit distributions reconstructed from exactly the
    same 20260704 threshold-count files used for (b)'s p=.10 gains.
    Same 20260703 selectors and 20260630 even2 decoder target. Each distance
    has 10,000,000 held-out shots. No intervention or hole-cutting is drawn.

All raw logits are nonnegative, verified from cumulative counts at zero.
Difference the per-class cumulative counts and combine adjacent native bins
to obtain nominal width .2. Correct counts occupy positive s, incorrect
counts are reflected to negative s. Exact stored cut widths set density.
Each histogram contains every shot and integrates to one. No smoothing or
nonzero-bin omission; zero bins appear as gaps on log axes. The entire
nonzero support fits inside [-7,7]. The q=.01 figure is preserved unchanged
in distribution_assembly_v1 for the later physical explanation.
Both gain axes remain logarithmic; black dashed lines mark g=1.
Gain interpolation, counting intervals and exclusions retain all limitations
documented in gain_assembly_v1/README.txt. In particular, d=9,p=.02 uses
6 and 54 bracketing failures; no new exact-acceptance measurements are implied.

Reproduce: python3 manuscript/figures/scripts/section3_results_layout_v4.py
The separate mechanism figure is planned as two panels stacked in one column.
''')
print(OUT/'section3_results.pdf')
