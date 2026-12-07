"""Local SVG editor for matplotlib-exported schematic SVGs.
Operations act on top-level <g id=...> groups: scale text about an anchor, translate groups,
edit absolute path coordinates, delete groups. No PDF text objects are touched."""
import re, json, subprocess, sys

def group_span(s, gid):
    i = s.index('<g id="%s"' % gid)
    # find matching </g>
    depth = 0; j = i
    for m in re.finditer(r'<g[\s>]|</g>', s[i:]):
        if m.group(0).startswith('</'):
            depth -= 1
            if depth == 0:
                return i, i + m.end()
        else:
            depth += 1
    raise ValueError(gid)

def set_transform(s, gid, tr):
    i, j = group_span(s, gid)
    head = s[i:j]
    assert head.startswith('<g id="%s">' % gid), head[:80]
    head = head.replace('<g id="%s">' % gid, '<g id="%s" transform="%s">' % (gid, tr), 1)
    return s[:i] + head + s[j:]

def delete(s, gid):
    i, j = group_span(s, gid)
    return s[:i] + s[j:]

def edit_paths(s, gid, fn):
    i, j = group_span(s, gid)
    seg = s[i:j]
    def repl(m):
        toks = re.findall(r'[A-Za-z]|-?[\d.]+(?:e-?\d+)?', m.group(1))
        out = []; nums = []
        for t in toks:
            if re.match(r'[A-Za-z]', t):
                out.append(t)
            else:
                nums.append(float(t))
                if len(nums) == 2:
                    x, y = fn(*nums); out.append('%.4f %.4f' % (x, y)); nums = []
        return ' d="%s"' % ' '.join(out)
    seg = re.sub(r'\sd="([^"]*)"', repl, seg)
    return s[:i] + seg + s[j:]

def anchor_pt(bb, spec):
    x0, y0, x1, y1 = bb
    ax = {'l': x0, 'c': (x0 + x1) / 2, 'r': x1}[spec[0]]
    ay = {'t': y0, 'c': (y0 + y1) / 2, 'b': y1}[spec[1]]
    return ax, ay

def scale_text(s, gid, bb, k=1.5, anchor='cc', dx=0, dy=0):
    ax, ay = anchor_pt(bb, anchor)
    tr = 'translate(%.4f %.4f) scale(%g) translate(%.4f %.4f)' % (ax + dx, ay + dy, k, -ax, -ay)
    return set_transform(s, gid, tr)
