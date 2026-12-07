"""Zero-based linear bars; frozen original-SS gains and 1-sigma bars."""
from pathlib import Path
import csv
import hashlib
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/figure1-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'manuscript/figures/candidates/mbqc_gain_propagation_20261026/interval_comparison.csv'
PREVIOUS=ROOT/'manuscript/figures/candidates/mbqc_gain_bars_20261026/provenance.json'
OUT=ROOT/'manuscript/figures/candidates/mbqc_gain_bars_linear_20261026'
OUT.mkdir(parents=True,exist_ok=True)
digest=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
assert digest==json.loads(PREVIOUS.read_text())['input_sha256']
with SOURCE.open() as f:
    rows=[r for r in csv.DictReader(f) if r['kind']=='baseline/selected']
assert len(rows)==12
COLORS={'nn':'#3F72B0','pgs':'#C0504D'}
def tint(color):
    return .52*np.array(to_rgb(color))+.48*np.ones(3)
def series(method,cut):
    chosen=[next(r for r in rows if r['method']==method and int(r['d'])==d
                 and float(r['acceptance'])==cut) for d in (5,7,9)]
    y,se=(np.array([float(r[k]) for r in chosen]) for k in ('gain','sigma'))
    assert np.all(np.isfinite(y)) and np.all(np.isfinite(se))
    assert np.all(se>=0) and np.all(y-se>0) and np.all(y>1)
    return y,se

plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],
    'mathtext.fontset':'stix','font.size':9,'axes.labelsize':9,'axes.linewidth':.8,
    'xtick.labelsize':8,'ytick.labelsize':8,'xtick.direction':'in',
    'ytick.direction':'in','xtick.top':False,'ytick.right':True,
    'pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(3.75,3.05))
fig.subplots_adjust(left=.15,right=.98,bottom=.15,top=.91)
x=np.arange(3)
for shift,method,cut in [(-.30,'pgs',.5),(-.13,'pgs',.2),(.13,'nn',.5),(.30,'nn',.2)]:
    y,se=series(method,cut)
    bars=ax.bar(x+shift,y,bottom=0,width=.155,
        color=tint(COLORS[method]) if cut==.5 else COLORS[method],
        edgecolor='none',linewidth=0,yerr=se,zorder=2,
        error_kw=dict(ecolor='.22',elinewidth=.7,capsize=2.0,capthick=.7))
    assert np.allclose([b.get_y()+b.get_height() for b in bars],y,rtol=0,atol=1e-13)
    assert all(b.get_y()==0 for b in bars)
    for xx,yy,ss,segment in zip(x+shift,y,se,bars.errorbar.lines[2][0].get_segments()):
        assert np.allclose(segment,[[xx,yy-ss],[xx,yy+ss]],rtol=0,atol=1e-12)

ax.set(yscale='linear',ylim=(0,50),xlim=(-.55,2.55),xticks=x,
       xticklabels=['5','7','9'],xlabel='Code distance $d$',
       ylabel=r'$g$')
ax.yaxis.set_major_locator(FixedLocator([0,10,20,30,40,50]))
ax.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
ax.yaxis.set_minor_locator(NullLocator())
ax.xaxis.set_minor_locator(NullLocator())
ax.tick_params(which='major',length=3,width=.7,top=False)
ax.axhline(1,color='.45',ls=(0,(3,3)),lw=.7,zorder=3)
ax.set_title(r'$p=q=0.005$',fontsize=8,pad=6)

legend=ax.legend(handles=[Patch(facecolor=COLORS['pgs'],edgecolor='none',label='String splitting'),
                         Patch(facecolor=COLORS['nn'],edgecolor='none',label='NN')],
    loc='upper left',bbox_to_anchor=(.02,.98),frameon=False,fontsize=7.5,
    borderaxespad=0,handlelength=1.25,handletextpad=.55,labelspacing=.4)
ax.add_artist(legend)
ax.legend(handles=[Patch(facecolor=tint('.25'),edgecolor='none',label=r'$a=0.5$'),
                   Patch(facecolor='.25',edgecolor='none',label=r'$a=0.2$')],
    loc='upper left',bbox_to_anchor=(.50,.98),frameon=False,fontsize=7.5,
    borderaxespad=0,handlelength=1.25,handletextpad=.55,labelspacing=.4)

for ext in ('png','pdf','svg'):
    fig.savefig(OUT/f'gain_grouped_bars.{ext}',dpi=300,facecolor='white')
plt.close(fig)
(OUT/'caption.txt').write_text(
    'Logical-error suppression gain for ten-block MBQC chains at p=q=p_readout=0.005. '
    'The gain is g=P_L(1)/P_L(a), where P_L is the full-chain logical error rate and a is '
    'the block-acceptance probability; each method uses its own unselected baseline. '
    'Red and blue denote the original string-splitting implementation and NN, respectively. '
    'Within each method pair, the light left bar denotes a=0.5 and the dark right bar a=0.2. '
    'The vertical axis is linear from 0 to 50 and bars start at zero. The dashed line at '
    'g=1 marks the no-selection reference. '
    'Error bars are unchanged propagated one-standard-deviation estimates using binomial '
    'marginal variances and neglecting baseline/selected covariance. They are not bootstrap '
    'intervals and do not include calibration or training uncertainty. No boundary-control '
    'results are included.\n')
(OUT/'provenance.json').write_text(json.dumps(dict(
    input=str(SOURCE),input_sha256=digest,p=.005,q=.005,p_readout=.005,
    rendering='Grouped bars with adjacent acceptances within each method. Linear y from0 to50; bar bottom=0; reference line=1; top=unchanged gain. Dark20%, light50%. No hatch or bar outline. Frameless factorized legends.',
    colors=COLORS,inches=[3.75,3.05],
    labels='Gain symbol g matches the local manuscript and existing figures. Parameter label p=q=0.005; full readout setting retained in caption.',
    processing='Unchanged original-SS input and propagated1-sigma. No refitting, smoothing, exclusions, or boundary correction.',
    status='Candidate only; old figures and manuscript preserved.',
    command='python manuscript/figures/scripts/plot_gain_linear_bars.py'),indent=2)+'\n')
print(OUT)
