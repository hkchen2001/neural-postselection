"""Replot the saved quantitative panels without cluster paths or manuscript files.

Figures 1--4: quantitative panels only; original schematic artwork is distributed
separately. Figures 5--8: complete numerical figures. This command does not run
inference or claim to recreate the manually composed final manuscript layouts.
Original rendering rules and archived table values are retained.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,csv,os
os.environ.setdefault('MPLCONFIGDIR',str(Path(os.environ.get('TMPDIR','/tmp'))/'neural-postselection-mpl'))
os.environ.setdefault('XDG_CACHE_HOME',str(Path(os.environ.get('TMPDIR','/tmp'))/'neural-postselection-cache'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator,FixedFormatter,FuncFormatter,StrMethodFormatter,NullLocator,NullFormatter,LogLocator,MultipleLocator
ROOT=Path(__file__).resolve().parents[1]
TABLES=ROOT/'data/figure_tables'

def read_csv(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        for key,value in row.items():
            try:row[key]=float(value)
            except (TypeError,ValueError):pass
    return rows

def save(fig,name):
    for ext in ('pdf','png'):
        fig.savefig(OUT/(name+'.'+ext),dpi=220,facecolor='white')
    plt.close(fig)

def common_style():
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix',
        'font.size':8,'axes.labelsize':9,'axes.titlesize':9,'axes.linewidth':.8,
        'xtick.labelsize':7.5,'ytick.labelsize':7.5,'xtick.direction':'in','ytick.direction':'in',
        'xtick.top':True,'ytick.right':True,'pdf.fonttype':42})

def figure1():
    rows=[r for r in read_csv(TABLES/'fig01/chain_counts.csv') if r['method']=='nn' and r['nominal_acceptance'] in (.5,1.)]
    bulk_rows=read_csv(TABLES/'fig01/perfect_bulk_counts.csv')
    args=SimpleNamespace(perfect_bulk=True,light_baselines=True)
    PS=[.005,.01,.02,.025]
    C={5:'#149BFF',7:'#FF8A3D',9:'#FF4B3E'};M={5:'o',7:'s',9:'^'}
    DS=[5,9]
    rows=[r for r in rows if int(r['d']) in DS]
    bulk_rows=[r for r in bulk_rows if r['d'] in DS]
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix',
     'font.size':12,'axes.labelsize':15.75,'axes.linewidth':.75,'xtick.labelsize':11.25,'ytick.labelsize':11.25,
     'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
     'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(3.375,3.375),facecolor='white')
    ax=fig.add_axes([.235,.165,.68,.745])
    for d in DS:
        for cut in (1.,.5):
            chosen=[]
            for p in PS:
                match=[r for r in rows if int(r['d'])==d and float(r['p'])==p
                       and float(r['nominal_acceptance'])==cut]
                assert len(match)==1
                chosen.append(match[0])
            y,lo,hi=(np.array([float(r[k]) for r in chosen]) for k in
                     ('chain_ler','chain_low95','chain_high95'))
            light=args.light_baselines and cut==1.
            color=.48*np.array(to_rgb(C[d]))+.52 if light else C[d]
            ax.errorbar(PS,y,yerr=[y-lo,hi-y],color=color,marker=M[d],ms=3.6,
                mfc=C[d] if cut==.5 else 'white',mec=color if light else 'black',
                mew=.55 if light else .3,lw=.85,
                ls='-' if cut==.5 or light else (0,(4,2)),elinewidth=.65,capsize=1.8,capthick=.6)
        if args.perfect_bulk:
            chosen=[next(r for r in bulk_rows if r['d']==d and r['p']==p) for p in PS]
            y,lo,hi=(np.array([r[k] for r in chosen]) for k in
                     ('chain_ler','chain_low95','chain_high95'))
            ax.errorbar(PS,y,yerr=[y-lo,hi-y],color=C[d],marker=M[d],ms=3.6,
                mfc='none',mec='black',mew=.3,lw=.95,ls=':',
                elinewidth=.65,capsize=1.8,capthick=.6)
    ax.set(xscale='log',yscale='log',xlim=(.0045,.028),ylim=(3e-8,.65),
           xlabel=r'$p$',ylabel=r'$P_{\mathrm{L}}$')
    ax.set_xticks(PS,[f'{p:g}' for p in PS])
    ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(which='major',length=3,width=.65)
    handles=[Line2D([],[],color=C[d],marker=M[d],ls='none',ms=3.4,mec='black',mew=.3,
                    label=rf'$d={d}$') for d in DS]
    if args.perfect_bulk:
        handles.append(Line2D([],[],ls='none',label=' '))
    if args.light_baselines:
        handles += [Line2D([],[],color='.25',lw=.85,ls='-',marker='o',ms=3.1,
                           mfc='.25',mec='black',mew=.3,label=r'NN ($\alpha=0.5$)'),
                    Line2D([],[],color='.65',lw=.85,ls='-',marker='o',ms=3.1,
                           mfc='white',mec='.65',mew=.55,label='No postselection')]
    else:
        handles += [Line2D([],[],color='.25',lw=.85,ls='-',label=r'NN ($\alpha=0.5$)'),
                    Line2D([],[],color='.25',lw=.85,ls=(0,(4,2)),label='No postselection')]
    if args.perfect_bulk:
        handles.append(Line2D([],[],color='.25',lw=.95,ls=':',label='Teleportation errors only'))
    import matplotlib.transforms as mtrans
    common=dict(fontsize=10.5,handletextpad=.35,labelspacing=.2,borderpad=.3,borderaxespad=0,
        frameon=True,fancybox=False,framealpha=1,facecolor='white',edgecolor='.35')
    dh=[h for h in handles if h.get_label().startswith('$d')]
    sh=[h for h in handles if not h.get_label().startswith('$d') and h.get_label().strip()]
    leg1=ax.legend(handles=dh,loc='upper left',bbox_to_anchor=(.025,.975),handlelength=.8,**common)
    leg1.get_frame().set_linewidth(.5);ax.add_artist(leg1)
    leg=ax.legend(handles=sh,loc='lower right',bbox_to_anchor=(.975,.025),handlelength=1.3,**common)
    leg.get_frame().set_linewidth(.5)
    for lab,dx in zip(ax.get_xticklabels(),[0,0,-4.5,3.5]):
        lab.set_transform(lab.get_transform()+mtrans.ScaledTranslation(dx/72,0,fig.dpi_scale_trans))
    fig.canvas.draw()
    assert not ax.child_axes
    assert len(ax.containers)==len(DS)*(3 if args.perfect_bulk else 2)
    assert max(float(r['chain_high95']) for r in rows)<ax.get_ylim()[1]
    save(fig,'fig01_panel_d')

def figure2():
    rows=[r for r in read_csv(TABLES/'fig02/interval_comparison.csv') if r['kind']=='baseline/selected']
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
    save(fig,'fig02_panel_d')

def figure3():
    plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],
     'mathtext.fontset':'stix','font.size':8,'axes.labelsize':9,'axes.linewidth':.75,
     'xtick.labelsize':7.5,'ytick.labelsize':7.5,'xtick.direction':'in',
     'ytick.direction':'in','xtick.top':True,'ytick.right':True,
     'pdf.fonttype':42,'svg.fonttype':'none'})
    W,H=7.1,2.5
    fig=plt.figure(figsize=(W,H),facecolor='white')
    axes=[fig.add_axes([x/W,.40/H,1.65/W,1.80/H]) for x in (3.04,5.27)]
    ac,ad=axes
    with np.load(TABLES/'fig03/histograms.npz') as z:
     edges=z['bin_edges'];centers=(edges[:-1]+edges[1:])/2
     for d,color,m in [(5,'#149BFF','o'),(7,'#FF8A3D','s'),(9,'#2CA02C','^')]:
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
    rows=read_csv(TABLES/'fig03/teleport_plotted_values.csv')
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
    save(fig,'fig03_panels_cd')

def figure4():
    rows=[r for r in read_csv(TABLES/'fig04/single_round_gains.csv') if r['panel']=='a' and r['acceptance']==.5]
    multi=np.genfromtxt(TABLES/'fig04/d_round_recorded_gains.csv',delimiter=',',names=True)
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
    save(fig,'fig04_panel_b')
    common_style()
    fig,c=plt.subplots(figsize=(2.6,3.0))
    fig.subplots_adjust(left=.25,bottom=.20,right=.98,top=.92)
    hist=dict(np.load(TABLES/'fig04/histograms_p01.npz'))
    centers=(hist['bin_edges'][:-1]+hist['bin_edges'][1:])/2
    dc={5:'#149BFF',7:'#FF8A3D',9:'#2CA02C'}
    dm={5:'o',7:'s',9:'^'}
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
    save(fig,'fig04_panel_c')

def figure5():
    rows=read_csv(TABLES/'fig05/conditioning_counts.csv')
    plt.rcParams.update({'font.family':'serif', 'font.serif':['STIXGeneral'], 'mathtext.fontset':'stix',
        'font.size':8, 'axes.labelsize':9, 'axes.titlesize':9, 'axes.linewidth':.8,
        'xtick.labelsize':7.5, 'ytick.labelsize':7.5, 'xtick.direction':'in', 'ytick.direction':'in',
        'xtick.top':True, 'ytick.right':True, 'pdf.fonttype':42})
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.7))
    fig.subplots_adjust(left=.09, right=.99, bottom=.10, top=.86, hspace=.42, wspace=.38)
    styles = {'single':('.4','s','--','white'), 'film':('#3178B8','o','-','#3178B8')}
    for row, p in enumerate([.025, .005]):
        for col, d in enumerate([5, 7, 9]):
            ax = axes[row, col]
            for model, (color, marker, ls, fc) in styles.items():
                rr = sorted([r for r in rows if (r['model'], int(r['d']), float(r['p'])) == (model,d,p)],
                            key=lambda r: float(r['actual_alpha']))
                x,y,lo,hi = (np.array([float(r[k]) for r in rr]) for k in ['actual_alpha','P_L','low95','high95'])
                assert all(int(r['n']) > 0 for r in rr) and np.all(y > 0)
                ax.errorbar(x,y,yerr=[y-lo,hi-y],color=color,marker=marker,ls=ls,mfc=fc,mec='black',mew=.3,
                            lw=.9,ms=3.1,elinewidth=.55,capsize=1.3)
            ax.set(yscale='log',xlim=(.15,1.04),title=rf'$d={d},\ p={p:g}$')
            ax.set_xticks([.2,.4,.6,.8,1.])
            ax.yaxis.set_minor_locator(NullLocator())
            if row == 1: ax.set_xlabel(r'$\alpha$')
            if col == 0: ax.set_ylabel(r'$P_{\mathrm{L}}$')
            ax.text(-.23,1.06,'('+chr(97+3*row+col)+')',transform=ax.transAxes,fontsize=9)
    labels = {'single':r'CNN baseline ($p_{\mathrm{train}}=0.025$)', 'film':r'FiLM, mixed-$p$ training'}
    handles=[Line2D([],[],color=c,marker=m,ls=ls,mfc=fc,mec='black',mew=.3,ms=3.2,lw=.9,label=labels[k])
             for k,(c,m,ls,fc) in styles.items()]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.99),ncol=2,fontsize=8,
               frameon=True,fancybox=False,edgecolor='.5')
    save(fig,'fig05')

def figure6():
    common_style()
    current=read_csv(TABLES/'fig06/full_mbqc_counts.csv')
    PS=[.025,.02,.01,.005];DS=[5,7,9];ALPHAS=[1.,.8,.6,.5,.4,.2]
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
    save(fig,'fig06')

def figure7():
    common_style()
    transfer=read_csv(TABLES/'fig07/transfer_effective_counts.csv')
    DS=[5,7,9]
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
    save(fig,'fig07')

def figure8():
    common_style()
    readout=read_csv(TABLES/'fig08/readout_training_counts.csv')
    DS=[5,7,9]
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
    save(fig,'fig08')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/figures')
    parser.add_argument('--figure',type=int,choices=range(1,9),action='append')
    args=parser.parse_args()
    OUT=args.output.resolve();OUT.mkdir(parents=True,exist_ok=True)
    renderers=[figure1,figure2,figure3,figure4,figure5,figure6,figure7,figure8]
    for number in args.figure or range(1,9):
        renderers[number-1]()
        print('Rendered figure',number,'quantitative panels to',OUT)
