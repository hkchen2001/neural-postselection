"""Insert the supplied Bell-preparation vector artwork into layout v2.

Run with the bundled Python (pypdf, reportlab). This changes presentation
only: both gain axes, their g=1 baselines, and the p=q=.1 histogram are
preserved directly from the existing vector PDF.
"""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import subprocess
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.pdfgen import canvas

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'manuscript/figures/candidates'
OUT=BASE/'section3_results_layout_v7'
OUT.mkdir(parents=True,exist_ok=True)
layout=BASE/'section3_results_layout_v7_base/section3_results.pdf'
artwork=ROOT/'manuscript/figures/figure_bell_prep_v5.pdf'
page=PdfReader(layout).pages[0]
art=PdfReader(artwork).pages[0]
width,height=float(page.mediabox.width),float(page.mediabox.height)
# Erase only the deliberate placeholder area, below the panel heading.
mask=BytesIO()
c=canvas.Canvas(mask,pagesize=(width,height))
c.setFillColorRGB(1,1,1)
c.rect(.045*72,.375*72,2.12*72,2.12*72,fill=1,stroke=0)
c.save();mask.seek(0)
page.merge_page(PdfReader(mask).pages[0])
x,y,w,h=.05*72,.38*72,2.10*72,2.10*72
aw,ah=float(art.mediabox.width),float(art.mediabox.height)
scale=min(w/aw,h/ah)
tx=x+(w-scale*aw)/2
ty=y+(h-scale*ah)/2
page.merge_transformed_page(art,Transformation().scale(scale).translate(tx,ty))
writer=PdfWriter();writer.add_page(page)
result=OUT/'section3_results.pdf'
with result.open('wb') as f:writer.write(f)
subprocess.run(['pdftoppm','-singlefile','-r','300','-png',str(result),str(result.with_suffix(''))],check=True)
(OUT/'assembly.json').write_text(json.dumps({
    'operation':'Replace placeholder with original Bell-preparation vector artwork',
    'source_files':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [layout,artwork]},
    'placement_points':[tx,ty,scale*aw,scale*ah],
    'uniform_scale':scale,
    'data_changes':False,
    'plot_provenance':'../section3_results_layout_v7_base/audit.json',
    'reproduce':'Bundled Python: manuscript/figures/scripts/assemble_section3_bell_v4.py'
},indent=2)+'\n')
print(result)
