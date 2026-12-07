"""Restyle the q=0.01 signed-logit distribution as a square assembly panel.

Original histogram binning and display smoothing are preserved. No fitting,
new smoothing, reweighting, or data selection. Reproduce from any directory.
"""
from pathlib import Path
import os,io,tarfile,json
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/figure1-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator,LogLocator,NullFormatter

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'manuscript/figures/candidates/distribution_assembly_v1'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],
 'mathtext.fontset':'stix','font.size':8,'axes.labelsize':9,
 'axes.linewidth':.75,'xtick.labelsize':7.5,'ytick.labelsize':7.5,
 'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
 'pdf.fonttype':42,'svg.fonttype':'none','lines.solid_capstyle':'round'})
colors={5:'#149BFF',7:'#FF8A3D',9:'#FF4B3E'}
markers={5:'o',7:'s',9:'^'}
bins=np.arange(-9.2,10.61,.2);centers=(bins[:-1]+bins[1:])/2
def smooth_side(p):
    kernel=np.array([.25,.5,.25]);w=(p>0).astype(float)
    num=np.convolve(p,kernel,'same');den=np.convolve(w,kernel,'same')
    out=np.zeros_like(p);valid=(w>0)&(den>0)
    out[valid]=num[valid]/den[valid]
    return out

size=(3.375,3.375);rect=[.18,.16,.75,.75]
fig=plt.figure(figsize=size,facecolor='white');ax=fig.add_axes(rect)
audit=[];arrays={'bin_edges':bins};prior=np.load(ROOT/'manuscript/figures/candidates/figure2_distribution_v1.npz')
with tarfile.open(ROOT/'EA_partial_gap_estimation/paper_dataset.tar.gz') as tar:
    for d in [5,7,9]:
        member=f'paper_dataset/B/20260715/analysis/d{d}_logits.npz'
        with np.load(io.BytesIO(tar.extractfile(member).read()),allow_pickle=False) as z:
            lg=z['logits'];y=z['y']
        assert lg.shape==y.shape and np.isfinite(lg).all() and np.isin(y,[0,1]).all()
        s=np.where(y==1,np.abs(lg),-np.abs(lg))
        count,_=np.histogram(s,bins=bins);pdf,_=np.histogram(s,bins=bins,density=True)
        assert count.sum()==len(s)
        assert np.isclose(np.sum(pdf*np.diff(bins)),1)
        nz=pdf>0;isolated=nz&~np.roll(nz,1)&~np.roll(nz,-1)
        shown=pdf.copy();shown[isolated]=0
        for mask in [centers<0,centers>=0]:shown[mask]=smooth_side(shown[mask])
        shown[shown==0]=np.nan
        assert np.array_equal(bins,prior['bin_edges'])
        assert np.allclose(pdf,prior[f'd{d}_raw_density'],rtol=0,atol=0)
        assert np.allclose(shown,prior[f'd{d}_display_density'],rtol=0,atol=0,equal_nan=True)
        ax.plot(centers,shown,color=colors[d],lw=1.05,zorder=3)
        valid=np.flatnonzero(np.isfinite(shown))
        selected=valid  # User requested every displayed bin to carry a marker.
        ax.plot(centers[selected],shown[selected],ls='none',marker=markers[d],
            ms=2.25,color=colors[d],mec='black',mew=.18,zorder=4)
        # User-requested display exclusion of isolated nonzero bins.
        # Preserve their counts and probability mass in arrays and audit.
        arrays.update({f'd{d}_counts':count,f'd{d}_raw_density':pdf,
                       f'd{d}_display_density':shown,f'd{d}_isolated':isolated})
        audit.append({'d':d,'samples':len(s),'correct':int(y.sum()),'source':member,
            'raw_integral':float(np.sum(pdf*np.diff(bins))),
            'isolated_bin_mass':float(np.sum(pdf[isolated]*np.diff(bins)[isolated])),
            'matches_previous_histogram_and_display':True})
prior.close()
ax.axvline(0,color='.65',lw=.55,ls=(0,(3,3)),zorder=0)
ax.set(xlim=(-9.2,10.6),ylim=(5e-6,.7),yscale='log',
       xticks=[-8,-4,0,4,8],xlabel=r'$s$',ylabel=r'$P(s)$')
ax.xaxis.set_minor_locator(MultipleLocator(2))
ax.yaxis.set_minor_locator(LogLocator(base=10,subs=np.arange(2,10)))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.tick_params(which='major',length=3,width=.65)
ax.tick_params(which='minor',length=1.7,width=.5)
ax.text(.035,.965,r'$p_{\mathrm{bell}}=0.1,\ q=0.01$',transform=ax.transAxes,
        ha='left',va='top',fontsize=7.3)
handles=[Line2D([],[],color=colors[d],lw=1.05,marker=markers[d],ms=2.25,
    mec='black',mew=.18,label=rf'$d={d}$') for d in [5,7,9]]
legend=ax.legend(handles=handles,loc='lower right',frameon=True,fancybox=False,framealpha=1,
    edgecolor='.3',fontsize=7.3,handlelength=1.6,labelspacing=.25,borderpad=.4)
legend.get_frame().set_linewidth(.5)
fig.canvas.draw()
renderer=fig.canvas.get_renderer()
for obj in [ax.xaxis.label,ax.yaxis.label,*ax.texts,legend]:
    b=obj.get_window_extent(renderer);f=fig.bbox
    assert b.x0>=f.x0 and b.y0>=f.y0 and b.x1<=f.x1 and b.y1<=f.y1
for ext in ['pdf','svg','png']:fig.savefig(OUT/f'signed_logit_distribution.{ext}',dpi=300)
plt.close(fig)
np.savez(OUT/'histograms.npz',**arrays)
(OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
(OUT/'assembly_geometry.json').write_text(json.dumps({
    'size_inches':size,'axes_rect_fraction':rect,
    'axes_bbox_pdf_points_from_bottom_left':[rect[0]*243,rect[1]*243,
                                            (rect[0]+rect[2])*243,(rect[1]+rect[3])*243]},indent=2)+'\n')
(OUT/'README.txt').write_text('''SIGNED-LOGIT DISTRIBUTION -- ASSEMBLY PANEL

Square 3.375 inch canvas and 2.53125 inch square plotting area. Geometry,
font sizes, boxed axes, and inward ticks match the gain assembly panels.
No title, panel letter, or explanatory labels. Vector PDF/SVG plus 300 dpi PNG.

Rendering-only revision. Source data, binning and the original three-bin
nonzero-support smoothing are unchanged and match the previous candidate
bit-for-bit. Blue/orange/red represent d=5/7/9 respectively. The lower
axis limit is raised from 1e-6 to 5e-6 to reduce empty space; no nonzero raw
density point is lost (the minimum is 1e-5). The upper limit is 0.7.
Filled circles/squares/triangles with thin black outlines identify d=5/7/9.
Each finite bin in the continuous display series is marked (smoothed where
originally smoothed). No marker subsampling remains. Marker counts are
76, 91, 90 for d=5,7,9; bin width remains 0.2. At the user's request,
isolated nonzero bins are omitted from display on both tails. They are real
data, including the d=5 positive-tail spike; all remain in histograms.npz.
Omitted mass is recorded in audit.json (about 4.5338% for d=5, 0.0002% for
d=7, and 0.0006643% for d=9). Disclose this display omission in the caption.
Do not renormalize the remaining points. Lines do not bridge zero-count bins.

Caption facts:
p_bell=0.1, q=0.01. Input is the single visible noisy layer; models and
labels correspond to the 20260715 experiment with the 20260712 even1ro
decoder target. Distances d=5,7,9 contain 500000,500000,301056 samples.
s=+|lambda| for decoder-correct samples and -|lambda| for decoder-wrong
samples; lambda is the neural logit. The sign is assigned from correctness,
not copied from the raw logit. Histograms use bin width 0.2, class-prior
weighting, and unit total probability. Three-bin binomial smoothing on each
sign's nonzero support supplies visual guides; isolated bins are not shown.
The smoothed lines are not separately renormalized density estimators.
The zero-score depletion is a diagnostic, not proof of a universal ranking
failure or asymptotic no-go theorem.

All samples lie inside the saved bins. Unsmoothed counts/densities, the
display arrays, source paths and numerical checks are retained in this folder.
No experimental input or manuscript text was modified.

Reproduce from the project root:
python3 manuscript/figures/scripts/plot_signed_logit_panel.py
Dependencies: Python, NumPy, Matplotlib.
''')
print('All three normalized histograms and display series match the prior candidate exactly.')
print(OUT/'signed_logit_distribution.pdf')
