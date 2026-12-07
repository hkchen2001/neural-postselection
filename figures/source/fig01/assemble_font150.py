"""Preview-only vector composition of Fig. 1 with panel text enlarged 1.5x.
Each panel keeps the SAME uniform scale as the approved composite
(overview_training_results_20261026_larger_axis_labels/provenance.json), so on-page
font sizes are exactly 1.5x the approved ones. Gaps/gutters absorb the extra width."""
from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
import json,subprocess,sys
from pypdf import PdfReader,PdfWriter,Transformation
from pypdf.generic import RectangleObject
from reportlab.pdfgen import canvas
from PIL import Image,ImageChops
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[3]
REF=json.loads((ROOT/'manuscript/figures/candidates/overview_training_results_20261026_larger_axis_labels/provenance.json').read_text())
SCALES=[p['scale'] for p in REF['placements']]
SOURCES=[OUT/'panel_ab/figure1_problem_v13_font150.pdf',OUT/'panel_c/figure_nn_training_v12_font150.pdf',OUT/'panel_d/nn_unselected_perfect_bulk.pdf']
def ink_box(path):
    page=PdfReader(path).pages[0];w=float(page.mediabox.width);h=float(page.mediabox.height)
    with TemporaryDirectory() as t:
        subprocess.run(['pdftoppm','-r','288','-singlefile','-png',str(path),t+'/p'],check=True)
        im=Image.open(t+'/p.png').convert('RGB')
    x0,y0,x1,y1=ImageChops.difference(im,Image.new('RGB',im.size,'white')).convert('L').point(lambda v:255 if v>3 else 0).getbbox()
    return page,[max(0,x0/im.width*w-.7),max(0,h-y1/im.height*h-.7),min(w,x1/im.width*w+.7),min(h,h-y0/im.height*h+.7)]
pages,boxes=zip(*[ink_box(p) for p in SOURCES])
width=511.2;margin=3.
widths=[(b[2]-b[0])*s for b,s in zip(boxes,SCALES)]
heights=[(b[3]-b[1])*s for b,s in zip(boxes,SCALES)]
slack=width-2*margin-sum(widths)
label_size=9*SCALES[0]
gap=min(8.,max(3.5,slack*.15));gutter=(slack-2*gap)/2
print([round(w,1) for w in widths],[round(b[0],1) for b in boxes],[round(b[2],1) for b in boxes]);assert gap>=2.5,(slack,gap,gutter)
H=max(heights);total_height=H+2*margin
writer=PdfWriter();dest=writer.add_blank_page(width=width,height=total_height)
ls=BytesIO();lab=canvas.Canvas(ls,pagesize=(width,total_height));lab.setFont('Times-Roman',label_size)
x=margin;placements=[]
for i,(page,box,s) in enumerate(zip(pages,boxes,SCALES)):
    g=0 if i==0 else gutter;ax=x+g;top=total_height-margin
    page.cropbox=RectangleObject(box)
    ty=top-s*box[3]
    dest.merge_transformed_page(page,Transformation().scale(s).translate(ax-s*box[0],ty))
    if i>0: lab.drawString(x,top-label_size*.8,f'({"bcd"[i]})')
    placements.append(dict(source=str(SOURCES[i].relative_to(ROOT)),crop=box,scale=s,x=ax,width=widths[i],height=heights[i]))
    x+=g+widths[i]+gap
lab.save();ls.seek(0);dest.merge_page(PdfReader(ls).pages[0])
out=OUT/'figure1_font150_preview.pdf';writer.write(out)
subprocess.run(['pdftoppm','-r','300','-singlefile','-png',str(out),str(out.with_suffix(''))],check=True)
(OUT/'assembly_provenance.json').write_text(json.dumps(dict(page_points=[width,total_height],gap=gap,gutter=gutter,
  scales_from_approved=SCALES,placements=placements),indent=2)+'\n')
print(json.dumps(dict(widths=widths,heights=heights,slack=slack,gap=gap,gutter=gutter,H=total_height),indent=1))
