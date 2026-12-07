"""Recolor only Fig. 4(c)'s d=9 curve and legend, preserving vector geometry.

Read the approved PDF from Git and replace six RGB drawing commands inside
the right-hand panel. Equal-length replacements preserve all PDF offsets.
"""
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
REL = 'figures/candidates/section3_results_layout_v7/section3_results.pdf'
data = subprocess.check_output(['git','show','243f185:'+REL],cwd=ROOT)
obj = re.search(rb'\n47 0 obj\n(.*?)\nendobj',data,re.S)
assert obj and b'/Filter' not in obj[1]
start = data.index(b'stream\n',obj.start())+len(b'stream\n')
end = data.index(b'\nendstream',start)
stream = data[start:end]
# The panel-c drawing begins after the middle-panel legend; its clip rectangle
# is unique and places all curve paths in the right-hand axes.
panel_start = stream.index(b'379.44 31.68 126.72 158.4 re W n')
prefix,tail = stream[:panel_start],stream[panel_start:]
pattern = rb'1\s+0\.2941176471\s+0\.2431372549\s+(RG|rg)'
def replacement(m):
    new=b'0.1725490196 0.6274509804 0.1725490196 '+m[1]
    # Retain file offsets by shortening redundant numeric precision if needed.
    new=b'0.172549 0.627451 0.172549 '+m[1]
    assert len(new)<=len(m[0])
    return new+b' '*(len(m[0])-len(new))
tail,n=re.subn(pattern,replacement,tail)
assert n==6,n
out=data[:start]+prefix+tail+data[end:]
assert len(out)==len(data)
(ROOT/REL).write_bytes(out)
print('Changed six color commands: panel-c curve and legend only.')
