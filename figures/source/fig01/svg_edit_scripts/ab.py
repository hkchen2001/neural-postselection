import json,sys,re
sys.path.insert(0,'.')
from svgedit import *
F='/mnt/user-data/uploads/online-NN-postselector/manuscript/figures/figure1_problem_v13.svg'
s=open(F).read(); s=re.sub(r' clip-path="url\(#[^)]*\)"','',s); bb=json.load(open('figure1_problem_v13.bbox.json'))
# --- shapes: widen "consume" box, move meter right, shorten connecting lines
L,R=3.5,9.0   # consume box grows left/right
c0,c1=142.6,177.1; mid=(c0+c1)/2
s=edit_paths(s,'patch_54',lambda x,y:(x-L if x<mid else x+R,y))
s=edit_paths(s,'line2d_70',lambda x,y:(min(x,c0-L),y))
MV=7.0
s=edit_paths(s,'line2d_71',lambda x,y:(c1+R if x<180 else x+MV,y))
for g in ['patch_57','line2d_84','line2d_85']: s=set_transform(s,g,'translate(%g 0)'%MV)
# shorten computation line and time arrow on the right
s=edit_paths(s,'line2d_1',lambda x,y:(min(x,231.0),y))
s=edit_paths(s,'patch_59',lambda x,y:(x-6.6 if x>150 else x,y))
# retry arc slightly up
s=set_transform(s,'patch_58','translate(0 -4)')
# --- texts x1.5
T={ 'text_3':('rc',3.6,0),     # memory or computation
    'text_4':('cc',0,2.5),     # decoding graph
    'text_5':('cb',0,0),       # S
    'text_6':('lc',0,0),       # select (a)
    'text_7':('lc',0,0),       # keep or discard
    'text_8':('cc',0,0),       # restart
    'text_17':('cc',0,-5),     # retry
    'text_16':('cb',0,0),      # S_vis
    'text_15':('lc',0,0),      # select (b)
    'text_1':('cc',0,0),       # ?
    'text_10':('rc',3.6,0),    # resource
    'text_11':('rc',3.6,0),    # computation
    'text_12':('cc',mid+(R-L)/2-mid,0), # consume (follow box centre)
    'text_13':('lc',-18,-28),  # boundary measured -> above meter
    'text_14':('cc',(R-L)/2,1.5),# teleportation...
    'text_18':('rc',-191,6.5), # time -> left of arrow start
}
for g,(a,dx,dy) in T.items(): s=scale_text(s,g,bb[g],1.5,a,dx,dy)

for g in ['text_2','text_9']: s=set_transform(s,g,'translate(-13 0)')
s=s.replace('width="244.8pt" height="217.44pt" viewBox="0 0 244.8 217.44"','width="259.8pt" height="217.44pt" viewBox="-15 0 259.8 217.44"',1)
open('ab_v1.svg','w').write(s)
import cairosvg; cairosvg.svg2pdf(bytestring=s.encode(),write_to='ab_v1.pdf')
