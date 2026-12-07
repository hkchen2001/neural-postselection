"""Render C/D at final size; reuse audited histograms and teleportation counts."""
from pathlib import Path
import os, csv, json, tarfile, io, hashlib
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mechanism-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, LogLocator, NullFormatter, FixedLocator, FixedFormatter

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'manuscript/figures/candidates/section3_four_panels_v2'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],
 'mathtext.fontset':'stix','font.size':8,'axes.labelsize':9,'axes.linewidth':.75,
 'xtick.labelsize':7.5,'ytick.labelsize':7.5,'xtick.direction':'in',
 'ytick.direction':'in','xtick.top':True,'ytick.right':True,
 'pdf.fonttype':42,'svg.fonttype':'none'})
W,H=7.1,2.5
fig=plt.figure(figsize=(W,H),facecolor='white')
axes=[fig.add_axes([x/W,.40/H,1.65/W,1.80/H]) for x in (3.04,5.27)]
ac,ad=axes
with np.load(ROOT/'manuscript/figures/candidates/distribution_assembly_v1/histograms.npz') as z:
 edges=z['bin_edges'];centers=(edges[:-1]+edges[1:])/2
 for d,color,m in [(5,'#149BFF','o'),(7,'#FF8A3D','s'),(9,'#FF4B3E','^')]:
  assert np.isclose(np.sum(z[f'd{d}_raw_density']*np.diff(edges)),1)
  ac.plot(centers,z[f'd{d}_display_density'],color=color,lw=.8,marker=m,
          ms=1.7,mec='black',mew=.16,label=rf'$d={d}$')
ac.axvline(0,color='.65',lw=.5,ls=(0,(3,3)),zorder=0)
ac.set(xlim=(-9.2,10.6),ylim=(5e-6,.7),yscale='log',xticks=[-8,-4,0,4,8],
       xlabel=r'$\tilde f_\theta$',ylabel=r'$P(\tilde f_\theta)$')
ac.xaxis.set_minor_locator(MultipleLocator(2))
ac.yaxis.set_minor_locator(LogLocator(base=10,subs=np.arange(2,10)))
ac.yaxis.set_minor_formatter(NullFormatter())
ac.text(.035,.965,r'$p=0.1,\ q=0.01$',transform=ac.transAxes,va='top',fontsize=7)
lc=ac.legend(loc='lower right',fontsize=6.8,frameon=True,fancybox=False,
 framealpha=1,edgecolor='.3',handlelength=1.4,labelspacing=.2,borderpad=.35)
lc.get_frame().set_linewidth(.5)
source=ROOT/'manuscript/figures/candidates/teleport_selection_v3/plotted_values.csv'
with source.open() as f:
 rows=[r for r in csv.DictReader(f) if float(r['p'])==.01 and r['method'] in ('nn','trivial')]
assert len(rows)==6
provenance=[]
with tarfile.open(ROOT/'EA_partial_gap_estimation/paper_dataset.tar.gz') as archive:
 for d in (5,7,9):
  member=f'paper_dataset/B/20260802/nobell_baseline/d{d}_N{d}_p0p01_nobell_baseline.npz'
  raw=archive.extractfile(member).read()
  with np.load(io.BytesIO(raw),allow_pickle=False) as z:
   meta=json.loads(str(z['metadata_json']))
   n=int(z['nobell_n_shots']);wrong=int(z['nobell_nominal_n_errors'])
  assert meta['distance']==d and meta['p']==.01 and meta['n_teleport']=='d'
  assert 'nominal = full-noise DEM' in meta['decoders']
  ref=next(r for r in rows if int(r['d'])==d and r['method']=='nn')
  nb=int(ref['baseline_n_shots']);wb=int(ref['baseline_n_wrong'])
  g=(wb/nb)/(wrong/n)
  se=np.sqrt((1-wb/nb)/wb+(1-wrong/n)/wrong)
  row={k:'' for k in rows[0]}
  row.update(p=.01,d=d,method='perfect',n_shots=n,n_wrong=wrong,ler=wrong/n,
    baseline_n_shots=nb,baseline_n_wrong=wb,g=g,low95=g*np.exp(-1.96*se),
    high95=g*np.exp(1.96*se),source=member)
  rows.append(row)
  provenance.append({'member':member,'sha256':hashlib.sha256(raw).hexdigest(),'metadata':meta})
(OUT/'perfect_resource_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
assert len(rows)==9
ad.axhline(1,color='black',lw=.7,ls=(0,(4,3)),zorder=0)
for method,color,marker,ls,label in [('perfect','#39875F','^',(0,(4,3)),'Perfect resource'),
 ('trivial','#FF8A3D','*','none','Trivial syndrome'),
 ('nn','#149BFF','o','-','Neural')]:
 data=sorted([r for r in rows if r['method']==method],key=lambda r:int(r['d']))
 d=np.array([int(r['d']) for r in data]);g=np.array([float(r['g']) for r in data])
 lo=np.array([float(r['low95']) for r in data]);hi=np.array([float(r['high95']) for r in data])
 for r in data:
  expected=(int(r['baseline_n_wrong'])/int(r['baseline_n_shots']))/(int(r['n_wrong'])/int(r['n_shots']))
  assert np.isclose(expected,float(r['g']),rtol=1e-12)
  if method=='nn': assert abs(float(r['acceptance'])-.5)<.01
 ad.errorbar(d,g,yerr=[g-lo,hi-g],color=color,ls=ls,lw=.95,marker=marker,
    ms=5.4 if method=='trivial' else 3.2,mfc='white' if method=='perfect' else color,mec='black',mew=.3,
    elinewidth=.65,capsize=1.6,label=label)
ad.set(xlim=(4.65,9.35),ylim=(.9,5.1),yscale='log',xticks=[5,7,9],xlabel=r'$d$',ylabel=r'$g$')
ad.xaxis.set_minor_locator(MultipleLocator(1))
ad.yaxis.set_major_locator(FixedLocator([1,2,3,4]))
ad.yaxis.set_major_formatter(FixedFormatter(['1','2','3','4']))
ad.yaxis.set_minor_locator(LogLocator(base=10,subs=np.arange(1,10)*.1))
ad.yaxis.set_minor_formatter(NullFormatter())
ad.text(.04,.965,r'$p=0.01,\ N=d$',transform=ad.transAxes,va='top',fontsize=7)
ad.text(.04,.865,r'$\alpha_{\mathrm{NN}}=50\%$',transform=ad.transAxes,va='top',fontsize=7)
handles,labels=ad.get_legend_handles_labels()
order=[2,1,0]
ld=ad.legend([handles[i] for i in order],[labels[i] for i in order],
 loc='lower left',bbox_to_anchor=(.015,.15),fontsize=6.5,
 frameon=True,fancybox=False,framealpha=1,edgecolor='.3',handlelength=1.6,
 labelspacing=.25,borderpad=.35)
ld.get_frame().set_linewidth(.5)
for ax in axes:
 ax.tick_params(which='major',length=3,width=.65)
 ax.tick_params(which='minor',length=1.7,width=.5)
for x,label in [(2.75,'(c)'),(4.98,'(d)')]:
 fig.text(x/W,2.29/H,label,fontsize=9,ha='left',va='baseline')
for ext in ('pdf','png','svg'):fig.savefig(OUT/f'data_panels.{ext}',dpi=300)
with (OUT/'teleport_plotted_values.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(OUT/'geometry.json').write_text(json.dumps({'size_inches':[W,H],
 'data_axes_inches':[[3.04,.40,1.65,1.80],[5.27,.40,1.65,1.80]],
 'teleport_p':.01,'teleport_N':'d','neural_acceptance':.5,
 'trivial_acceptances':[float(r['acceptance']) for r in rows if r['method']=='trivial'],
 'perfect_resource':'p_bell=q_ancilla=0; other noise and nominal decoder unchanged'},indent=2)+'\n')
print(OUT/'data_panels.pdf')
