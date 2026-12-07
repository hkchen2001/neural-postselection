"""Compare fixed counts with conservative intervals and delta-method bars."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/figure1-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUT = ROOT/'manuscript/figures/candidates/mbqc_gain_errors_20261026'
OUT = ROOT/'manuscript/figures/candidates/mbqc_gain_propagation_20261026'
OUT.mkdir(parents=True, exist_ok=True)
with (INPUT/'chain_counts.csv').open() as f:
    rows = list(csv.DictReader(f))
for r in rows:
    for k in ('d','n_wrong','n_chains'):
        r[k] = int(r[k])
    for k in ('p','nominal_acceptance','chain_ler'):
        r[k] = float(r[k])
    assert r['chain_ler'] == r['n_wrong']/r['n_chains']

def get(method,d,p,cut):
    return next(r for r in rows if (r['method'],r['d'],r['p'],r['nominal_acceptance'])==(method,d,p,cut))

def intervals(a,b):
    x,y = a['chain_ler'],b['chain_ler']
    v=x/y
    # Delta method with binomial plug-in variances and zero covariance.
    se=v*np.sqrt((1-x)/a['n_wrong']+(1-y)/b['n_wrong'])
    bounds=[]
    for r in (a,b):
        w,n=r['n_wrong'],r['n_chains']
        bounds.append((beta.ppf(.0125,w,n-w+1),beta.ppf(.9875,w+1,n-w)))
    return v,se,bounds[0][0]/bounds[1][1],bounds[0][1]/bounds[1][0]

MODE='conservative'
def ratio(a,b):
    v,se,lo,hi=intervals(a,b)
    if MODE=='conservative': return v,lo,hi
    z=1.96 if MODE=='delta95' else 1.
    return v,v-z*se,v+z*se

# Reuse exactly the preceding plot's line styles, positions, axes, and legends.
source=HERE/'plot_latest_gain_errors.py'
nodes=[n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef)
       and n.name in ('plot_error','draw_gain','draw_ratio')]
values=[]
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),globals())
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix',
    'font.size':9,'axes.labelsize':11,'axes.linewidth':.8,'xtick.labelsize':9,
    'ytick.labelsize':9,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,
    'ytick.right':True,'pdf.fonttype':42,'svg.fonttype':'none'})
MODES=[('conservative','Conservative 95%'),('delta95',r'Propagation: $\pm1.96\sigma$ (approx. 95%)'),
       ('delta68',r'Propagation: $\pm1\sigma$')]
for name,draw in [('gain_vs_distance',draw_gain),('ss_vs_nn_gain',draw_ratio)]:
    fig,axes=plt.subplots(1,3,figsize=(12.3,3.65))
    fig.subplots_adjust(left=.06,right=.988,bottom=.18,top=.87,wspace=.30)
    for ax,(mode,title) in zip(axes,MODES):
        MODE=mode
        draw(ax)
        ax.set_title(title,fontsize=10,pad=10)
    for ext in ('png','pdf','svg'):
        fig.savefig(OUT/f'{name}_comparison.{ext}',dpi=220)
    plt.close(fig)
    for mode,title in MODES[1:]:
        MODE=mode
        fig,ax=plt.subplots(figsize=(4.1,3.65))
        fig.subplots_adjust(left=.18,right=.96,bottom=.18,top=.88)
        draw(ax); ax.set_title(title,fontsize=10,pad=10)
        for ext in ('png','pdf'):
            fig.savefig(OUT/f'{name}_{mode}.{ext}',dpi=300)
        plt.close(fig)

table=[]
old=list(csv.DictReader((INPUT/'gain_values.csv').open()))
for r in old:
    d,a=int(r['d']),float(r['acceptance'])
    if r['kind']=='SS/NN':
        x,y=get('pgs',d,.005,a),get('nn',d,.005,a)
    else:
        x,y=get(r['method'],d,.005,1.),get(r['method'],d,.005,a)
    v,se,lo,hi=intervals(x,y)
    assert np.allclose([v,lo,hi],[float(r[k]) for k in ('gain','low95','high95')],rtol=1e-12)
    table.append(dict(kind=r['kind'],method=r['method'],d=d,acceptance=a,gain=v,
        sigma=se,delta95_low=v-1.96*se,delta95_high=v+1.96*se,conservative_low=lo,conservative_high=hi))
with (OUT/'interval_comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
(OUT/'provenance.json').write_text(json.dumps(dict(
    input=str(INPUT/'chain_counts.csv'),input_sha256=hashlib.sha256((INPUT/'chain_counts.csv').read_bytes()).hexdigest(),
    source_provenance=json.loads((INPUT/'provenance.json').read_text()),
    formula='R=x/y; sigma_R=R*sqrt((1-x)/k_x+(1-y)/k_y). Binomial plug-in marginal variances; covariance set to zero.',
    caveats='Zero covariance is an approximation, not established for paired/shared simulation samples, especially baseline/selected ratios. Full delta variance includes -2*Cov(x,y)/(x*y) inside relative variance. Aggregate counts do not identify this covariance. Cuts are not independent replicates. 1.96 sigma is approximate pointwise 95%, not exact or stopping-adjusted. No calibration/training or implementation uncertainty.',
    preserved='Identical point estimates, data, acceptance, colors, line styles, markers, axis limits. Only uncertainty prescription changes. Accepted figures untouched.'),indent=2)+'\n')
for r in table:
    if r['kind']=='SS/NN' and r['d']==9 and r['acceptance'] in (.2,.5): print(r)
print(OUT)
