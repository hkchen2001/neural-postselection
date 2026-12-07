"""Font-150% copy of overview_training_results_20261026_larger_axis_labels/plot_right_panel.py.
Data selection, intervals and styling unchanged; only text sizes x1.5, legend split, and tick-label nudges."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os

os.environ.setdefault('MPLCONFIGDIR','/private/tmp/figure1-mpl')
import numpy as np
from scipy.stats import beta
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from matplotlib.ticker import NullLocator

ROOT=Path(__file__).resolve().parents[4]
SOURCE=ROOT/'manuscript/figures/candidates/mbqc_topup_20261015/chain_counts.csv'
REFERENCE=ROOT/'manuscript/figures/candidates/mbqc_log_p_20261021/provenance.json'
ARCHIVE=ROOT/'EA_partial_gap_estimation/paper_dataset.tar.gz'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--perfect-bulk',action='store_true')
parser.add_argument('--light-baselines',action='store_true')
args=parser.parse_args()
folder='mbqc_nn_unselected_perfect_bulk_20261026' if args.perfect_bulk else 'mbqc_nn_vs_unselected_20261026'
OUT=Path(__file__).resolve().parent/'panel_d'
OUT.mkdir(parents=True,exist_ok=True)
reference=json.loads(REFERENCE.read_text())
assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()==reference['archive_sha256']
with SOURCE.open() as f:
    rows=[r for r in csv.DictReader(f) if r['method']=='nn'
          and float(r['nominal_acceptance']) in (.5,1.)]
assert len(rows)==24
for r in rows:
    w,n=int(r['n_wrong']),int(r['n_chains'])
    y,lo,hi=w/n,float(beta.ppf(.025,w,n-w+1)),float(beta.ppf(.975,w+1,n-w))
    assert 0<lo<y<hi<1
    assert np.allclose([y,lo,hi],[float(r[k]) for k in
        ('chain_ler','chain_low95','chain_high95')],rtol=1e-10,atol=0)
    assert abs(float(r['measured_acceptance'])-float(r['nominal_acceptance']))<.005

PS=[.005,.01,.02,.025];DS=[5,7,9]
C={5:'#149BFF',7:'#FF8A3D',9:'#FF4B3E'};M={5:'o',7:'s',9:'^'}
bulk_rows=[];bulk_inputs=[]
if args.perfect_bulk:
    grouped={};identities=set()
    for folder in ('clean_bulk_chain_confirmation_20261026','clean_bulk_p_grid_20261026'):
        run=ROOT/'output'/folder
        plan_path=run/'production_plan.json';bulk_inputs.append(plan_path)
        plan=json.loads(plan_path.read_text())
        for job in plan['fixed_production_jobs']:
            name=job.get('name',f"d{job['d']}_s{job['seed']}")
            path=run/f'{name}.json';bulk_inputs.append(path)
            r=json.loads(path.read_text())
            p=job.get('p',.005);d=job['d']
            assert r['status']=='complete' and r['n_chains']==job['shots']==r['fixed_shots']
            assert (r['p'],r['d'],r['seed'])==(p,d,job['seed'])
            assert r['n_blocks']==10 and r['rounds']==10*d
            assert r['validation']['dem_geometry_exact'] and r['validation']['single_fault_failures']==0
            assert r['validation']['noisy_detector_layers']==list(range(0,10*d+1,d))
            identity=(d,p,r['seed']);assert identity not in identities;identities.add(identity)
            grouped.setdefault((d,p),[]).append(r)
    assert set(grouped)=={(d,p) for d in DS for p in PS}
    for (d,p),rs in sorted(grouped.items()):
        assert len({r['nominal_dem_sha256'] for r in rs})==1
        assert len({r['clean_circuit_sha256'] for r in rs})==1
        assert len({r['noise'] for r in rs})==1
        assert len({r['decoder'] for r in rs})==1
        w,n=sum(r['n_wrong'] for r in rs),sum(r['n_chains'] for r in rs)
        lo,hi=float(beta.ppf(.025,w,n-w+1)),float(beta.ppf(.975,w+1,n-w))
        assert 0<lo<w/n<hi<1
        bulk_rows.append(dict(d=d,p=p,n_wrong=w,n_chains=n,chain_ler=w/n,
                              chain_low95=lo,chain_high95=hi,n_seeds=len(rs)))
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
stem='nn_unselected_perfect_bulk' if args.perfect_bulk else 'nn_vs_unselected'
for ext in ('png','pdf','svg'):
    fig.savefig(OUT/f'{stem}.{ext}',dpi=300,facecolor='white')
plt.close(fig)
with (OUT/'plotted_values.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
(OUT/'caption.txt').write_text(
    'Full-chain logical-error probability P_L versus p=q=p_readout for ten-block '
    'chains of 10d rounds, at d=5,9. Solid lines and filled markers: neural '
    'selection at nominal block acceptance alpha=0.5. '
    + ('Light solid lines and hollow ' if args.light_baselines else 'Dashed lines and hollow ')+
    'markers: no postselection (acceptance 1), using the matching NN evaluation '
    'stream. All original selected NN counts and 95% Clopper-Pearson intervals '
    'are preserved. Baselines use measured wrong-chain / total-chain counts; '
    'no ratios or inferred baseline rates are used. Both axes are logarithmic. '
    'Lines guide the eye; no fitting or smoothing. The selected and unselected '
    'estimates share candidate streams; marginal intervals are not a paired '
    'significance test. SS curves and the SS/NN ratio inset are removed.\n'
    + ('Dotted lines (Teleportation errors only): directly simulated perfect-bulk reference at every (d,p). '
       'All block-interior data faults and all check-measurement faults are removed, '
       'while initial, nine seam, and final readout data-fault layers retain rate p. '
       'Joint MWPM uses the unchanged nominal full-chain p=q=p_readout=p model '
       'at each p. The reference has no measurement noise; p on its horizontal '
       'axis denotes retained boundary-data noise. It is a physical control, '
       'not a proven lower bound on conditional selection. p=.005 reuses only '
       'the completed independent confirmation run. Other rates are new direct '
       'simulations with fixed shot budgets; no per-block or code-capacity '
       'conversion is used.\n' if args.perfect_bulk else ''))
(OUT/'provenance.json').write_text(json.dumps(dict(
    source_csv=str(SOURCE.relative_to(ROOT)),source_csv_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    reference_figure_provenance=str(REFERENCE.relative_to(ROOT)),
    archive_sha256=reference['archive_sha256'],
    change='Preserve selected NN curves and acceptance=1 baselines; no SS or inset. Add directly simulated perfect-bulk references when requested.',
    baseline_rendering='Light tinted solid lines and open markers; NN saturated solid with filled markers; perfect bulk dotted. Rendering only.' if args.light_baselines else 'Dashed lines and open markers',
    perfect_bulk_inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in bulk_inputs},
    p_grid=PS,distances=DS,acceptances=[.5,1.],intervals='Unchanged 95% Clopper-Pearson count intervals, verified from integer counts.',
    command='python3 '+str(Path(__file__).resolve().relative_to(ROOT))+(' --perfect-bulk' if args.perfect_bulk else '')+(' --light-baselines' if args.light_baselines else '')),indent=2)+'\n')
if args.perfect_bulk:
    with (OUT/'perfect_bulk_counts.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(bulk_rows[0]));writer.writeheader();writer.writerows(bulk_rows)
    print(json.dumps(bulk_rows,indent=2))
print(OUT)
