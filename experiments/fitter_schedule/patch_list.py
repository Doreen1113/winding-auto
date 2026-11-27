"""Patch names whose vp_meta bbox z range overlaps [z0, z0+1000) (sprint-2 rule).  python patch_list.py <z0> <out>"""
import json, os, sys
z0 = float(sys.argv[1]); z1 = z0 + 1000; M = os.path.join(os.environ.get('VC_DATA', 'data'), 'spiral_PHercParis4_official', 'vp_meta')
out = []
for f in sorted(os.listdir(M)):
    b = json.load(open(f'{M}/{f}')).get('bbox')
    if b and b[0][2] < z1 and b[1][2] >= z0: out.append(f[:-5])
open(sys.argv[2], 'w').write('\n'.join(out) + '\n'); print(len(out))
