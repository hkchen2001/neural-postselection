"""Render composition-ready panels without altering data or prior candidates.

Imports the same data and plotting functions used in neural_gain_two_panels.py.
Run: python3 manuscript/figures/scripts/export_gain_assembly_panels.py
"""
from pathlib import Path
import json, hashlib, csv
import neural_gain_two_panels as source
from matplotlib.lines import Line2D

plt=source.plt
out=source.ROOT/'manuscript/figures/candidates/gain_assembly_v1'
out.mkdir(parents=True,exist_ok=True)
size=(3.375,3.375)
rect=[.18,.16,.75,.75]
metadata={'size_inches':size,'axes_rect_fraction':rect,'panels':{},
    'display_exclusions':[{'panel':'gain_vs_distance','p':.02,'d':11,
        'acceptance':[.5,.9], 'reason':'User-requested omission of unusual transfer points; disclose in caption.'}]}
handles=[Line2D([],[],color=source.COLOR[p],marker=source.MARK[p],
    ms=3.2,mec='black',mew=.35,lw=.9,label=rf'$p={p:.2f}$') for p in source.PS]
for name,fn in [('gain_vs_distance',source.plot_a),('gain_vs_acceptance',source.plot_b)]:
    fig=plt.figure(figsize=size,facecolor='white')
    ax=fig.add_axes(rect)
    fn(ax)
    ax.set_title('')
    if name=='gain_vs_distance':
        ax.set_xlabel(r'$d$')
        acceptance_legend=ax.get_legend()
        ax.add_artist(acceptance_legend)
        loc='upper left'
    else:
        ax.set_xlabel('acceptance rate (%)')
        for text in ax.texts:
            if text.get_text()==r'$d=7$':
                text.set_position((.05,.94));text.set_ha('left')
        loc='upper right'
    legend=ax.legend(handles=handles,loc=loc,ncol=2,
        frameon=True,fancybox=False,framealpha=1,edgecolor='.3',
        fontsize=7.0,handlelength=1.15,handletextpad=.35,
        columnspacing=.65,labelspacing=.25,borderpad=.35)
    legend.get_frame().set_linewidth(.5)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    bounds=fig.bbox
    # Check all visible text and the common color legend fit the fixed canvas.
    for obj in [*fig.findobj(source.matplotlib.text.Text),legend]:
        if not obj.get_visible() or (hasattr(obj,'get_text') and not obj.get_text()):continue
        b=obj.get_window_extent(renderer)
        # Log-axis minor tick labels can be invisible or outside the range.
        if isinstance(obj,source.matplotlib.text.Text) and obj not in ax.texts and obj not in [ax.xaxis.label,ax.yaxis.label]:
            continue
        assert b.x0>=bounds.x0-1 and b.y0>=bounds.y0-1 and b.x1<=bounds.x1+1 and b.y1<=bounds.y1+1,(name,str(obj))
    for ext in ['pdf','svg','png']:
        fig.savefig(out/f'{name}.{ext}',dpi=300,facecolor='white')
    metadata['panels'][name]={
        'pdf':f'{name}.pdf',
        'axes_bbox_pdf_points_from_bottom_left':[
            rect[0]*size[0]*72,rect[1]*size[1]*72,
            (rect[0]+rect[2])*size[0]*72,(rect[1]+rect[3])*size[1]*72],
        'pdf_sha256':hashlib.sha256((out/f'{name}.pdf').read_bytes()).hexdigest()}
    plt.close(fig)
(out/'assembly_geometry.json').write_text(json.dumps(metadata,indent=2)+'\n')
with open(out/'plotted_values.csv','w') as f:
    writer=csv.DictWriter(f,fieldnames=list(source.records[0])+['displayed'])
    writer.writeheader()
    for record in source.records:
        excluded=record['panel']=='a' and record['p']==.02 and record['d']==11
        writer.writerow({**record,'displayed':not excluded and record['gain'] is not None
            and bool(source.np.isfinite(record['gain']))})
(out/'README.txt').write_text('''COMPOSITION-READY NEURAL GAIN PANELS

gain_vs_distance.pdf / .svg / .png
gain_vs_acceptance.pdf / .svg / .png

Both panels: identical square 3.375 x 3.375 inch canvas and square
2.53125 x 2.53125 inch plotting areas, with matching axes boxes,
STIX serif/math fonts, embedded vector text and lines in PDF, 300 dpi PNG.
No panel letters, standalone titles, or explanatory footnotes.
Legends are inside the axes; there is no external header or legend strip.
Essential axes, noise-rate legend, acceptance legend (distance panel), and
d=7 annotation (acceptance panel) remain. PDF is the preferred composition
source. Use the same uniform scale for both, align their visible axes boxes,
and add panel letters after composition. Do not stretch one dimension.
Exact axes positions are in assembly_geometry.json.

All original counts, interpolation definitions, colors, and uncertainty
calculations are preserved. Revision: include the d=9,p=0.02,A=50% estimate
instead of suppressing it under the earlier arbitrary 10-error rule. Its
error bars are approximate counting intervals; interpolation uncertainty is
not included. See plotted_values.csv for current values. Earlier candidate
exports remain unchanged and may omit this point.

Important caption facts to carry into the final figure:
- Models trained at p=q=0.10; lower rates are transfer evaluations.
- Legend entries give p; q=p for all curves. Explain this in the caption.
- g is baseline LER / postselected LER; gray dashed g=1 is random selection.
- Distance panel uses interpolated selected LER at A=50% and A=90%.
- p=0.02,d=9,A=50% is now plotted. The interpolation uses 6 and 54 errors
  at acceptance 0.351 and 0.702. This is an interpolated estimate, not a
  direct measurement at 50% acceptance. Approximate error bars reflect
  counting uncertainty only; broad bracketing cuts add unquantified
  interpolation uncertainty.
- The p=q=0.02,d=11 points at 50% and 90% acceptance are omitted from
  the distance panel at the user's request. Other d=11 noise rates remain.
  This is a display exclusion, not missing data or a failed simulation.
  Original counts and estimates remain in plotted_values.csv, marked
  displayed=False. Disclose the exclusion in the final caption and retain
  the complete comparison in supporting material.
- Acceptance panel shows saved threshold points at d=7; sparse markers are
  display-only. Missing low-count portions are not interpolated across.
- Error bars are approximate 95% counting intervals with overlap covariance;
  they exclude training variation and interpolation uncertainty.
- Low-p acceptance brackets can be broad; consult the original candidate's
  notes and CSV before interpreting precisely matched acceptance.

Full provenance and processing details:
../neural_gain_two_panels_v1_notes.txt
../neural_gain_two_panels_v1.csv

Regenerate from project root:
python3 manuscript/figures/scripts/export_gain_assembly_panels.py
''')
print(out)
