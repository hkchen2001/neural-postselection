"""Three-panel preview: preserve original single-round estimates and add Bell3D gains."""
from pathlib import Path
import os,csv
os.environ.setdefault('MPLCONFIGDIR','/tmp/nn_mpl_preview')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter
P=Path(__file__).resolve().parent
with (P/'single_round_gains.csv').open() as f:
 rows=[r for r in csv.DictReader(f) if r['panel']=='a' and float(r['acceptance'])==.5]
for r in rows:
 for k in ['p','d','gain','low95','high95']:r[k]=float(r[k])
multi=np.genfromtxt(P/'recorded_gains.csv',delimiter=',',names=True)
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix',
 'font.size':8,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,
 'axes.linewidth':.7,'xtick.direction':'in','ytick.direction':'in',
 'xtick.top':True,'ytick.right':True,'pdf.fonttype':42})
fig=plt.figure(figsize=(2.3785,3.0))
a=fig.add_axes([.15,.58,.81,.25]); b=fig.add_axes([.15,.15,.81,.25])
fig.text(.005,.98,'(b)',va='top',fontsize=10)
colors={.10:'#347FA3',.06:'#328573',.04:'#B88428',.02:'#AE5270'}
marks={.10:'o',.06:'s',.04:'^',.02:'D'}
def draw(ax,rr,key,color,mark,label):
 x=np.array([r[key] for r in rr]); g=np.array([r['gain'] for r in rr])
 lo=np.array([r['low95'] for r in rr]); hi=np.array([r['high95'] for r in rr])
 return ax.errorbar(x,g,yerr=[g-lo,hi-g],color=color,lw=.85,marker=mark,
 ms=3,mec='black',mew=.3,capsize=1.6,elinewidth=.6,label=label)
for p in [.10,.06,.04,.02]:
 rr=sorted([r for r in rows if r['p']==p and r['displayed']=='True'],key=lambda r:r['d'])
 draw(a,rr,'d',colors[p],marks[p],f'{p:.2f}')
leg=a.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=4,fontsize=5.8,
 title='Single round: $p=q$',title_fontsize=6.5,frameon=False,handlelength=.9,
 columnspacing=.45,labelspacing=.1,borderpad=0,borderaxespad=0)
a.add_artist(leg)
line,=a.plot(multi['d'],multi['gain_50pct'],marker='*',linestyle=(0,(4,2.5)),color='#8064a2',lw=1.3,ms=5,
 mec='black',mew=.25,label='$d$ rounds\n$p=0.025$')
a.legend(handles=[line],loc='upper right',bbox_to_anchor=(.985,.94),frameon=False,
 fontsize=6.1,handlelength=1.3,handletextpad=.4,borderpad=0,borderaxespad=0)
for d,col,m in [(5,'#149BFF','o'),(7,'#FF8A3D','s'),(9,'#2CA02C','^')]:
 draw(b,sorted([r for r in rows if r['d']==d],key=lambda r:r['p']),'p',col,m,str(d))
for ax in [a,b]:
 ax.set(yscale='log',ylim=(.8,100),ylabel='$g$')
 ax.axhline(1,color='black',ls=(0,(4,3)),lw=.8,zorder=1)
 ax.yaxis.set_major_locator(FixedLocator([1,2,10,50]))
 ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}'))
 ax.yaxis.set_minor_formatter(NullFormatter())
 ax.tick_params(which='major',length=2.6,width=.6)
 ax.tick_params(which='minor',length=1.5,width=.45)
 ax.xaxis.labelpad=0
 ax.yaxis.labelpad=2
a.set(xlim=(4.65,11.35),xticks=[5,7,9,11],xlabel='$d$')
b.set(xlim=(.014,.106),xticks=[.02,.06,.10],xlabel='$p=q$')
b.legend(loc='upper right',ncol=3,title='$d$',fontsize=6.4,title_fontsize=6.6,
 frameon=False,handlelength=1.1,columnspacing=.6,labelspacing=.1,borderpad=.1)
fig.text(.56,.45,r'$\alpha=50\%$',ha='center',fontsize=8)
fig.savefig(P/'comparison_b.pdf');fig.savefig(P/'comparison_b.png',dpi=250)
