import json,re,sys
sys.path.insert(0,'.')
from svgedit import *
F='/mnt/user-data/uploads/online-NN-postselector/manuscript/figures/figure_nn_training_v12.svg'
s=open(F).read(); bb=json.load(open('figure_nn_training_v12.bbox.json'))
allbb={}
for line in open('c_groups.txt'):
    p=line.split(); allbb[p[0]]=list(map(float,p[1:5]))
s=re.sub(r' clip-path="url\(#[^)]*\)"','',s)
DY=14; SH=14; ORX=249.5           # lower block shift down; circle column shift right
X=dict(CNN_R=8, A_L=8, )
tr={}                   # gid -> [dx,dy]
def T(g,dx=0,dy=0):
    a=tr.setdefault(g,[0,0]); a[0]+=dx; a[1]+=dy
lower=[g for g,b in allbb.items() if b[1]>=100 and not g.startswith('text_')]
for g in lower: T(g,0,DY)
def pw(g,fx=lambda x,y:x,fy=lambda x,y:y):
    global s; s=edit_paths(s,g,lambda x,y:(fx(x,y),fy(x,y)))
def step(t,a,b): return lambda x,y:(x+a if x<t else x+b)
def stepy(t,a,b): return lambda x,y:(y+a if y<t else y+b)
# ---------- top
pw('patch_7',step(54,-5,5),stepy(13,-1,1))
pw('line2d_75',lambda x,y:84.2 if x<100 else x+SH)
T('patch_62',SH,0)
# ---------- middle
pw('patch_8',step(150,0,SH),stepy(73,-3.5,3.5))
for g in ['patch_61','patch_58']: T(g,SH,0)
T('text_9',SH,0)
pw('line2d_76',lambda x,y:x+SH if x<200 else ORX, lambda x,y:y+DY+12 if y>100 else y)
T('patch_71',ORX-236.16,12)
pw('patch_63',fy=lambda x,y:y+DY if y>100 else y)    # S_vis arrow longer
# ---------- lower block (coords before DY)
pw('patch_4',fy=lambda x,y:y-5 if y<110 else y)
pw('patch_21',step(70,0,11.4),stepy(114,-1.5,1.5))
pw('line2d_5',lambda x,y:110 if x<120 else 208)
# CNN box
pw('patch_5',step(75,0,8))
for g in ['patch_%d'%i for i in range(10,19)]+['patch_54','patch_55','patch_56','patch_57']+['line2d_%d'%i for i in range(66,74)]: T(g,4,0)
T('patch_67',4,0)
pw('patch_65',step(108,7,4.5))                      # arrow CNN->attention 111.6-117.5
pw('patch_3',step(130,7.5,17.5))                    # attention container 118.5-167.4
pw('patch_19',step(130,5.4,19.2))                   # inner box 120-165.5
T('patch_68',12.2,0)
pw('patch_66',step(151,21,19.5))                      # arrow -> 169-176.5
pw('patch_20',step(183,18,32.2))                  # readout box 177.5-238
pw('line2d_74',lambda x,y:178.5 if y<150 else 238, lambda x,y:151.2)
T('patch_69',12.1,0)
pw('patch_2',step(128,0,32.4))                      # outer container right 242
pw('patch_4',step(128,0,32.4))
# output arrow and BCE
T('patch_70',12.1,0); pw('patch_70',fy=lambda x,y:y+12 if y>190 else y)
pw('patch_22',step(196,-12,15),stepy(216,-2,2)); T('patch_22',0,12)
open('c_stage.svg','w').write(s)
# ---------- texts
def S(g,a,dx=0,dy=0,k=1.5):
    global s; extra=DY if bb[g][1]>=100 else 0
    s=scale_text(s,g,bb[g],k,a,dx,dy+extra)
S('text_2','cc')                       # Simulation
S('text_3','lc',0,-0.5)                # S=(..)
S('text_4','cc',0,-3)                  # S_vis
S('text_5','lc',1,0)                   # S_hid
S('text_6','cb',0,0)                   # S
S('text_7','cc',SH/2,0)                # Reference decoder
S('text_8','cb',SH,0)                  # ell hat
S('text_10','lc',79.4,31)              # ell_true -> right of vertical line
S('text_21','cc',172-209.7,7-DY*0)     # y=1[...] under decoder/circle
S('text_17','cc',5.7,0)                # Noise rate p
S('text_18','rc',242.5-196.6,-3)         # Noise-rate conditioning
S('text_13','cc',4,0)                  # Residual CNN
S('text_14','cc',143-130.6,0)          # Attention blocks
S('text_12','lb',0,0)                  # f_theta
S('text_20','rc',205-196.3,6)        # f_theta(S_vis;p)
S('text_19','cc',(155.08+239.68)/2-195.88,12)          # Weighted BCE
# readout box: replace two-line texts with single lines, stacked
def replace_group_content(s,gid,new):
    i,j=group_span(s,gid); return s[:i]+'<g id="%s">%s</g>'%(gid,new)+s[j:]
st="font-size: 10.5px; font-family: 'STIXGeneral', serif; text-anchor: middle; fill: #111111"
cx=(175.1+241)/2
s=replace_group_content(s,'text_15','<text style="%s" x="%.2f" y="%.2f">Mean pooling</text>'%(st,cx,143.6+DY))
s=replace_group_content(s,'text_16','<text style="%s" x="%.2f" y="%.2f">Output head</text>'%(st,cx,162.9+DY))
for g in ['text_1','text_11']: s=delete(s,g)
for g,(dx,dy) in tr.items():
    if dx or dy: s=set_transform(s,g,'translate(%g %g)'%(dx,dy))
s=s.replace('width="241.2pt" height="227.52pt" viewBox="0 0 241.2 227.52"','width="256pt" height="262pt" viewBox="0 0 256 262"',1)
open('c_v1.svg','w').write(s)
import cairosvg; cairosvg.svg2pdf(bytestring=s.encode(),write_to='c_v1.pdf')
