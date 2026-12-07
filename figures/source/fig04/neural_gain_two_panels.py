"""Two gain panels from archived counts. Run from any working directory.

Panel a retains the project's linear interpolation of selected LER versus
acceptance. Low positive counts are retained in panel a with approximate
counting intervals; zero-count brackets require separate interval treatment.
Panel b uses actual saved threshold points, with no interpolation/smoothing.
"""
from pathlib import Path
import os,io,tarfile,csv,json
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/figure1-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'manuscript/figures/candidates';OUT.mkdir(exist_ok=True,parents=True)
PS=[.10,.06,.04,.02];DS=[5,7,9,11]
COLOR={.10:'#347FA3',.06:'#328573',.04:'#B88428',.02:'#AE5270'}
MARK={.10:'o',.06:'s',.04:'^',.02:'D'}
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],
 'mathtext.fontset':'stix','font.size':8,'axes.labelsize':9,'axes.linewidth':.75,
 'xtick.labelsize':7.5,'ytick.labelsize':7.5,'xtick.direction':'in','ytick.direction':'in',
 'xtick.top':True,'ytick.right':True,'pdf.fonttype':42,'svg.fonttype':'none'})
data={};audit=[];records=[]
with tarfile.open(ROOT/'EA_partial_gap_estimation/paper_dataset.tar.gz') as tar:
    for p in PS:
        folder='20260704/results' if p==.1 else f'20260718/results_p{round(100*p):02d}'
        for d in DS:
            name=f'paper_dataset/B/{folder}/d{d}_online_postsel.npz'
            with np.load(io.BytesIO(tar.extractfile(name).read()),allow_pickle=False) as z:
                n=int(z['n_total']);w=n-int(z['n_correct'])
                k=z['n_kept'].astype(float);x=k-z['n_kept_correct']
                assert np.all((x>=0)&(x<=k)&(k<=n)&(x<=w)&(k-x<=n-w))
                assert np.all(np.diff(k)<=0) and np.all(np.diff(x)<=0)
                assert np.allclose(z['acceptance_rate'],k/n,rtol=1e-6)
                valid=k>0;err=x[valid]/k[valid]
                assert np.allclose(z['postselected_error'][valid],err,rtol=2e-4,atol=6e-8)
                # Unique acceptance values have identical counts; retain one.
                unique,idx=np.unique(k,return_index=True);idx=idx[unique>0]
                k=k[idx];x=x[idx];a=k/n
                data[p,d]=dict(n=n,w=w,k=k,x=x,a=a,source=name)
                audit.append(dict(p=p,d=d,n=n,baseline_wrong=w,source=name))

def ci_from_cells(g,cells,gradient):
    n=sum(cells);v=np.dot(cells,gradient**2)-np.dot(cells,gradient)**2/n
    assert v>=-1e-12
    se=np.sqrt(max(0,v))
    return g*np.exp(-1.96*se),g*np.exp(1.96*se)

def measured(z,j):
    n,w=z['n'],z['w'];k,x=z['k'][j],z['x'][j]
    if x<10:return (np.nan,np.nan,np.nan)
    g=w*k/(n*x)
    c=np.array([x,k-x,w-x,n-k-w+x])
    h=np.array([1/w+1/k-1/x,1/k,1/w,0.])
    lo,hi=ci_from_cells(g,c,h)
    return g,lo,hi

def interpolated(p,d,A):
    z=data[p,d];a=z['a'];j=int(np.searchsorted(a,A))
    if j==0 or j==len(a):raise ValueError('Target outside saved range')
    i=j-1;n,w=z['n'],z['w'];k1,k2=z['k'][[i,j]];x1,x2=z['x'][[i,j]]
    t=(A-a[i])/(a[j]-a[i]);e=(1-t)*x1/k1+t*x2/k2
    rec=dict(panel='a',p=p,d=d,acceptance=A,a_low=a[i],a_high=a[j],
             wrong_low=int(x1),wrong_high=int(x2),gain=None,low95=None,high95=None)
    if min(x1,x2)<=0:
        rec['status']='unresolved zero-count bracket';records.append(rec)
        return np.nan,np.nan,np.nan
    g=(w/n)/e
    # Multinomial cells: strict kept, annulus between cuts, outside loose cut;
    # each split into wrong/correct. Fixed interpolation weights; boundaries
    # and trained-model variability are not included in these intervals.
    c=np.array([x1,k1-x1,x2-x1,k2-k1-x2+x1,w-x2,n-k2-w+x2])
    assert np.all(c>=0)
    de=np.array([(1-t)*(k1-x1)/k1**2+t*(k2-x2)/k2**2,
                 -(1-t)*x1/k1**2-t*x2/k2**2,
                 t*(k2-x2)/k2**2,-t*x2/k2**2,0.,0.])
    grad=np.array([1/w,0,1/w,0,1/w,0])-de/e
    lo,hi=ci_from_cells(g,c,grad)
    rec.update(gain=g,low95=lo,high95=hi,status='interpolated selected LER')
    records.append(rec)
    return g,lo,hi

panel_a={(p,A):np.array([interpolated(p,d,A) for d in DS]) for p in PS for A in [.5,.9]}
panel_b={}
for p in PS:
    z=data[p,7];mask=(z['a']>=.2)&(z['a']<=1)
    idx=np.flatnonzero(mask);vals=np.array([measured(z,j) for j in idx])
    panel_b[p]=(z['a'][idx],vals)
    for j,v in zip(idx,vals):
        records.append(dict(panel='b',p=p,d=7,acceptance=z['a'][j],a_low='',a_high='',
            wrong_low=int(z['x'][j]),wrong_high='',gain=v[0],low95=v[1],high95=v[2],
            status='saved threshold' if np.isfinite(v[0]) else 'omitted: fewer than 10 errors'))

def style(ax):
    ax.set_yscale('log');ax.set_ylim(.82,120)
    ax.yaxis.set_major_locator(FixedLocator([1,2,5,10,20,50,100]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:g}'))
    ax.tick_params(which='major',length=3,width=.65)
    ax.tick_params(which='minor',length=1.8,width=.5)
    ax.axhline(1,color='.5',ls=(0,(3,3)),lw=.7,zorder=0)
    ax.set_ylabel(r'$g$')

def plot_a(ax):
    style(ax)
    for p in PS:
        for A,ls in [(.5,'-'),(.9,(0,(4,2)))]:
            vals=panel_a[p,A].copy()
            # User-requested display exclusion; retain source counts and
            # computed estimates in the data exports for provenance.
            if p==.02:
                vals[DS.index(11),:]=np.nan
            g,lo,hi=vals.T
            ax.errorbar(DS,g,yerr=[g-lo,hi-g],color=COLOR[p],ls=ls,lw=.9,
                marker=MARK[p],mfc=COLOR[p] if A==.5 else 'white',mec='black',mew=.35,
                ms=3.2,capsize=2,elinewidth=.65,zorder=3)
    ax.set(xlim=(4.65,11.35),xticks=DS,xlabel=r'Code distance $d$')
    handles=[Line2D([],[],color='.2',ls=ls,marker='o',ms=3,mfc=fc,mec='black',mew=.35,
        lw=.9,label=f'{A}% accepted') for A,ls,fc in [(50,'-','.2'),(90,(0,(4,2)),'white')]]
    ax.legend(handles=handles,loc='upper right',fontsize=7.3,frameon=False,
              handlelength=2,borderaxespad=.5)
    ax.set_title('Distance dependence',fontsize=9,pad=7)

def plot_b(ax):
    style(ax)
    for p in PS:
        a,vals=panel_b[p];g,lo,hi=vals.T
        ax.plot(a*100,g,color=COLOR[p],lw=.95)
        good=np.flatnonzero(np.isfinite(g))
        chosen=np.unique([good[np.argmin(abs(a[good]-target))] for target in np.linspace(.2,1,9)])
        ax.errorbar(a[chosen]*100,g[chosen],yerr=[g[chosen]-lo[chosen],hi[chosen]-g[chosen]],
            color=COLOR[p],ls='none',marker=MARK[p],ms=3.1,mec='black',mew=.35,
            capsize=1.6,elinewidth=.6)
    ax.set(xlim=(18,102),xticks=[20,40,60,80,100],xlabel=r'Acceptance $A$ (%)')
    ax.text(.95,.92,r'$d=7$',transform=ax.transAxes,ha='right',fontsize=9)
    ax.set_title('Acceptance dependence',fontsize=9,pad=7)

def render_review():
    fig,axes=plt.subplots(1,2,figsize=(7.1,3.30))
    fig.subplots_adjust(left=.08,right=.985,bottom=.22,top=.80,wspace=.24)
    plot_a(axes[0]);plot_b(axes[1]);axes[1].set_ylabel('')
    for ax,label in zip(axes,['(a)','(b)']):ax.text(-.15,1.05,label,transform=ax.transAxes,fontsize=10)
    handles=[Line2D([],[],color=COLOR[p],marker=MARK[p],ms=3.2,mec='black',mew=.35,lw=1,
                label=rf'${p:.2f}$') for p in PS]
    fig.legend(handles=handles,title=r'Test noise $p=q$',loc='upper center',bbox_to_anchor=(.54,1.015),
        ncol=4,frameon=False,fontsize=8,title_fontsize=8,handlelength=1.8,columnspacing=2)
    fig.text(.535,.085,r'All selectors trained at $p=q=0.10$; error bars: 95% counting intervals.',
        ha='center',fontsize=7.1,color='.3')
    fig.text(.535,.035,r'(a) Interpolated cuts, including low-count points.  (b) Saved cuts.',
        ha='center',fontsize=6.9,color='.35')
    for ext in ['pdf','png','svg']:fig.savefig(OUT/f'neural_gain_two_panels_v1.{ext}',dpi=300)
    plt.close(fig)
    for letter,fn in [('a',plot_a),('b',plot_b)]:
        f,a=plt.subplots(figsize=(3.375,3.05));f.subplots_adjust(left=.17,right=.97,bottom=.18,top=.78)
        fn(a)
        f.legend(handles=handles,loc='upper center',ncol=4,frameon=False,fontsize=7,
            title=r'Test noise $p=q$',title_fontsize=7.5,columnspacing=.8,handlelength=1.4)
        for ext in ['png','svg']:f.savefig(OUT/f'neural_gain_panel_{letter}_v1.{ext}',dpi=300)
        plt.close(f)
    with open(OUT/'neural_gain_two_panels_v1.csv','w') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
    with open(OUT/'neural_gain_two_panels_v1_audit.json','w') as f:json.dump(audit,f,indent=2)
    print('Verified all 16 source cells; wrote combined figure and separate panel previews.')


if __name__ == "__main__":
    render_review()
