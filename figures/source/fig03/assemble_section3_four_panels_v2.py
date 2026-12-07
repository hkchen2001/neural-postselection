"""Insert the supplied A/B vector schematics into the four-panel layout."""
from pathlib import Path
from io import BytesIO
import hashlib, json, subprocess
from pypdf import PdfReader,PdfWriter,Transformation
from reportlab.pdfgen import canvas
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'manuscript/figures/candidates/section3_four_panels_v2'
base=OUT/'data_panels.pdf'
page=PdfReader(base).pages[0]
placements=[]
sources=[base]
for part,y in [('a',1.55),('b',.65)]:
 path=ROOT/f'manuscript/figures/figure_leftcol_{part}_v3.pdf'
 src=PdfReader(path).pages[0];sources.append(path)
 scale=2.55*72/float(src.mediabox.width)
 page.merge_transformed_page(src,Transformation().scale(scale).translate(.045*72,y*72))
 placements.append({'part':part,'scale':scale,'x_inches':.045,'y_inches':y})
labels=BytesIO();c=canvas.Canvas(labels,pagesize=(7.1*72,2.5*72))
c.setFont('Times-Roman',9)
c.drawString(.015*72,2.29*72,'(a)');c.drawString(.015*72,1.45*72,'(b)')
c.save();labels.seek(0);page.merge_page(PdfReader(labels).pages[0])
w=PdfWriter();w.add_page(page);out=OUT/'section3_four_panels.pdf'
with out.open('wb') as f:w.write(f)
subprocess.run(['pdftoppm','-singlefile','-r','220','-png',str(out),str(out.with_suffix(''))],check=True)
(OUT/'assembly.json').write_text(json.dumps({'placements':placements,
 'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
 'data_processing_changes':False},indent=2)+'\n')
(OUT/'README.txt').write_text("""SECTION III FOUR-PANEL FIGURE v2
A/B artwork and C histogram display are unchanged from v1.
D replaces syndrome count with trivial syndrome and perfect-resource references.
All curves use the 20260720 common unselected baseline at each d.
NN/trivial counts and intervals are copied from teleport_selection_v3.
Perfect-resource counts: 20260802/nobell_baseline, NOMINAL full-noise decoder,
not the matched decoder. p_bell=q_ancilla=0; P0 encoding, idle, destructive
readout remain noisy. Independent-stream log-ratio 95% intervals use the
same calculation as other curves. The separate 20260802 baselines are not pooled.
Noise p=.01, N=d. NN targets 50% per-pair acceptance; trivial acceptance is
48.2012%, 23.4490%, 8.9660% at d5/7/9. This is not an equal-cost comparison.
Perfect resource is a noise-removal reference, not a postselection method or
rigorous upper bound. No matched-decoder advantage is mixed into the plot.
Log gain axis, g=1 baseline, no fitted curves or interpolation.
Reproduce: plot_section3_four_panels_v2.py then assemble_section3_four_panels_v2.py.
""")
print(out)
