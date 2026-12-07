"""Compare measured teleportation benefit at actual per-pair acceptance.

Run from the project root with python3 manuscript/figures/scripts/plot_teleport_selection_panel.py.
Reads archives without extracting or modifying inputs; no interpolation or fits.
"""
from pathlib import Path
import os, io, tarfile, json, csv, hashlib
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/figure1-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'manuscript/figures/candidates/teleport_selection_v1'
OUT.mkdir(parents=True, exist_ok=True)
ARCHIVE = ROOT / 'EA_partial_gap_estimation/paper_dataset.tar.gz'
TRIVIAL = ROOT / 'EA_partial_gap_estimation/teleport_trivial_pooled.tar.gz'
P = .01
COLORS = {5: '#149BFF', 7: '#FF8A3D', 9: '#FF4B3E'}
MARKERS = {5: 'o', 7: 's', 9: '^'}
SIZE = (3.375, 3.375)
RECT = [.18, .16, .75, .75]
records = []
sources = []

def read(tar, name):
    raw = tar.extractfile(name).read()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        meta = json.loads(str(z['metadata_json']))
        state = json.loads(str(z['state_json']))
    sources.append(dict(archive=Path(tar.name).name, member=name,
                        sha256=hashlib.sha256(raw).hexdigest(), metadata=meta))
    assert meta['distance'] == meta['n_teleport']
    assert meta['p_bell'] == meta['q'] == meta['p_idle'] == P
    return meta, state

def record(d, gate, target, stream, baseline, source):
    n, w = stream['n_shots'], stream['n_wrong']
    nb, wb = baseline['n_shots'], baseline['n_wrong']
    assert 0 < w < n and 0 < wb < nb
    acc = stream['n_pat_accepted'] / stream['n_pat_sampled']
    assert 0 < acc <= 1
    g = (wb / nb) / (w / n)
    # Approximate independent-stream binomial delta interval for log ratio.
    # The same baseline is reused across all methods within each distance.
    se = np.sqrt((1-wb/nb)/wb + (1-w/n)/w)
    records.append(dict(d=d, p=P, method=gate, target_acceptance=target,
                        acceptance=acc, n_shots=n, n_wrong=w, ler=w/n,
                        baseline_n_shots=nb, baseline_n_wrong=wb,
                        baseline_ler=wb/nb, g=g,
                        low95=g*np.exp(-1.96*se), high95=g*np.exp(1.96*se),
                        source=source))

with tarfile.open(ARCHIVE) as t, tarfile.open(TRIVIAL) as u:
    for d in COLORS:
        name = f'paper_dataset/B/20260720/results_pooled/d{d}_N{d}_p0p01_pooled_teleport.npz'
        meta, state = read(t, name)
        assert '/20260703/online_models/' in meta['checkpoint']
        baseline = state['baseline:1']
        for gate in ('nn', 'count'):
            for target in (.5, .7, .9):
                record(d, gate, target, state[f'{gate}:{target:g}'], baseline, name)
        name = f'results_trivial_pooled/d{d}_N{d}_p0p01_trivial_pooled.npz'
        meta_t, state_t = read(u, name)
        assert meta['method'] == meta_t['method']
        for st in state_t.values():
            assert st['n_shots'] >= meta_t['shots_max'] or (
                st['n_shots'] >= meta_t['shots_min'] and st['n_wrong'] >= meta_t['min_wrong'])
        record(d, 'trivial', '', state_t['trivial'], baseline, name)

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'],
    'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 9,
    'axes.linewidth': .75, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
fig = plt.figure(figsize=SIZE, facecolor='white')
ax = fig.add_axes(RECT)
ax.axhline(1, color='.55', lw=.65, ls=(0, (4, 3)), zorder=0)
for d, color in COLORS.items():
    for method, ls, fill in [('count', (0, (3, 2)), 'white'), ('nn', '-', color)]:
        rows = sorted([r for r in records if r['d'] == d and r['method'] == method],
                      key=lambda r: r['acceptance'])
        g = np.array([r['g'] for r in rows])
        err = np.array([[r['g']-r['low95'] for r in rows],
                        [r['high95']-r['g'] for r in rows]])
        ax.errorbar([100*r['acceptance'] for r in rows], g, yerr=err,
                    color=color, ls=ls, lw=.85, marker=MARKERS[d], ms=3.5,
                    mfc=fill, mec='black', mew=.3, elinewidth=.6, capsize=1.8,
                    capthick=.6, zorder=3 if method == 'nn' else 2)
    r = next(r for r in records if r['d'] == d and r['method'] == 'trivial')
    ax.errorbar(100*r['acceptance'], r['g'],
                yerr=[[r['g']-r['low95']], [r['high95']-r['g']]],
                ls='none', marker='*', ms=8, color=color, mfc=color,
                mec='black', mew=.35, elinewidth=.7, capsize=2, capthick=.6, zorder=4)
ax.set(xlim=(0, 100), ylim=(.85, 4.05), xlabel='acceptance rate (%)', ylabel=r'$g$')
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_yticks([1, 2, 3, 4])
ax.xaxis.set_minor_locator(MultipleLocator(10))
ax.yaxis.set_minor_locator(MultipleLocator(.5))
ax.tick_params(which='major', length=3, width=.65)
ax.tick_params(which='minor', length=1.7, width=.5)
ax.text(.04, .96, r'$p=0.01$', transform=ax.transAxes, va='top', fontsize=8)
handles = [Line2D([], [], color=COLORS[d], marker=MARKERS[d], ls='none',
                  ms=3.5, mec='black', mew=.3, label=rf'$d={d}$') for d in COLORS]
leg = ax.legend(handles=handles, loc='upper right', bbox_to_anchor=(1., 1.),
                ncol=3, fontsize=7, handlelength=.65, handletextpad=.3,
                columnspacing=.55, borderpad=.35, frameon=True, fancybox=False,
                edgecolor='.35', framealpha=1)
leg.get_frame().set_linewidth(.5)
ax.add_artist(leg)
methods = [Line2D([], [], color='.2', lw=.85, marker='o', ms=3.2,
                  mec='black', mew=.3, label='NN'),
           Line2D([], [], color='.2', lw=.85, ls=(0, (3, 2)), marker='o',
                  mfc='white', mec='black', mew=.3, ms=3.2, label='syndrome count'),
           Line2D([], [], color='.2', marker='*', ls='none', ms=7,
                  mec='black', mew=.3, label='trivial syndrome')]
leg2 = ax.legend(handles=methods, loc='upper right', bbox_to_anchor=(1., .89),
                 fontsize=7, handlelength=1.7, handletextpad=.4, labelspacing=.3,
                 borderpad=.4, frameon=True, fancybox=False, edgecolor='.35', framealpha=1)
leg2.get_frame().set_linewidth(.5)
fig.canvas.draw()
assert abs(ax.get_window_extent().width-ax.get_window_extent().height) < 1e-8
for obj in (ax.xaxis.label, ax.yaxis.label, leg, leg2, *ax.texts):
    b = obj.get_window_extent(fig.canvas.get_renderer())
    assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= fig.bbox.x1 and b.y1 <= fig.bbox.y1
for ext in ('pdf', 'svg', 'png'):
    fig.savefig(OUT / f'teleport_selection.{ext}', dpi=300, facecolor='white')
plt.close(fig)
with (OUT / 'plotted_values.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader(); writer.writerows(records)
(OUT / 'provenance.json').write_text(json.dumps(sources, indent=2)+'\n')
(OUT / 'assembly_geometry.json').write_text(json.dumps(dict(size_inches=SIZE,
    axes_rect_fraction=RECT, axes_bbox_pdf_points_from_bottom_left=[
        RECT[0]*SIZE[0]*72, RECT[1]*SIZE[1]*72,
        (RECT[0]+RECT[2])*SIZE[0]*72, (RECT[1]+RECT[3])*SIZE[1]*72]), indent=2)+'\n')
(OUT / 'README.txt').write_text('''TELEPORTATION SELECTION COMPARISON — candidate panel

Square 3.375-inch canvas and square axes matching the approved gain panels.
Production: teleport_selection.pdf (vector); review: .png; editable vector: .svg.
No standalone title, panel letter, causal annotation, fitted curve, or smoothing.
All 21 measured selection points at p=0.01 and d=5,7,9 are displayed.
Connected NN/count points are guides to the eye, not interpolated estimates.

Definitions and provenance:
- Repeated Knill teleportation, N=d, p_bell=q=p_idle=0.01.
- NN checkpoints are the 20260703 single-visible-layer preparation models,
  trained at p_bell=q=0.1, transferred without retraining.
- g = unselected teleportation logical-error rate / selected logical-error rate.
- X is the measured per-Bell-pair acceptance, NOT whole-chain acceptance.
- NN and count target 50%,70%,90%; plotted X uses actual saved pattern tallies.
- Trivial accepts iff visible joint-parity count is zero. Its acceptance is
  naturally different at each d; no equal-acceptance NN comparison is implied.
- The same 20260720 baseline is used for all methods within a distance,
  including 20260803 trivial results. This avoids comparing ratios with
  independently fluctuating denominators. No baseline counts are pooled:
  the two runs reuse baseline random seeds and cannot be assumed independent.
- The independent baseline and selected-stream count approximation gives
  95% log-ratio delta intervals. Intervals ignore adaptive-stopping corrections,
  threshold-calibration uncertainty and training variation. Shared-baseline
  uncertainty correlates the plotted g values within each distance.
- Raw archives are unchanged. Exact archive members, their SHA-256 checksums,
  and metadata are in provenance.json; all plotted tallies are in plotted_values.csv.
- g=1 reference is no reduction relative to the unselected baseline.

Interpretation:
This panel measures downstream utility and compares gates. It does not itself
establish target mismatch as the cause. NN lacks a consistent advantage over
count at equal acceptance in this slice; trivial has stronger reductions at
lower acceptance. The panel does not establish trivial dominance at equal cost,
nor does it compare the original preparation metric numerically with teleportation.
Noise acts on idle and readout stages as well as Bell preparation. Prep is assumed
fast; retry-induced idle penalties are not simulated in these experiments.

Suggested caption:
Logical-error reduction g for N=d repeated teleportations at
p_Bell=q=p_idle=0.01, versus measured per-pair acceptance. Solid and dashed
curves show preparation-trained neural selection and syndrome-count selection;
stars denote acceptance only of trivial visible syndromes. Colors identify code
distance. All methods at a given distance share the unselected reference rate.
Error bars show approximate 95% counting intervals; lines guide the eye.
The neural gate provides limited additional downstream benefit over syndrome
count, while stricter trivial-syndrome selection trades acceptance for larger
error reduction.

Regenerate:
python3 manuscript/figures/scripts/plot_teleport_selection_panel.py
''')
print(OUT)
for r in records:
    if r['method'] == 'trivial':
        print(f"d={r['d']}: trivial acceptance={100*r['acceptance']:.3f}%, g={r['g']:.4f}")
