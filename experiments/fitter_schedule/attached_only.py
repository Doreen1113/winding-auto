"""Write human train PCL files that keep only the points fit_spiral attaches to a patch (from a
merge_dump_attach.py dump of the same dataset), so no human collection becomes an unattached strip.
Collections with < 2 attached points are dropped. Also reports the largest theta gap (about the
umbilicus) between consecutive kept points, because cross-patch seam counting assumes |dtheta| < pi.
    python attached_only.py <attach.json> <train_dir> <umbilicus.json> <out_dir>"""
import json, sys, os, math, numpy as np
A, tr, umb, out = sys.argv[1:5]
D = json.load(open(A))
U = json.load(open(umb))['control_points']; uz = np.array([p['z'] for p in U], float)
ux = np.array([p['x'] for p in U], float); uy = np.array([p['y'] for p in U], float)
def theta(p):  # p = [x, y, z]
    cx, cy = np.interp(p[2], uz, ux), np.interp(p[2], uz, uy)
    return math.atan2(p[1] - cy, p[0] - cx)
att = {}
for r in D['cross_patch']:
    att[(r['group'], r['name'])] = {int(p['id']): p for p in r['attached']}
os.makedirs(out, exist_ok=True)
for fn in ('same_windings.json', 'relative_windings.json'):
    d = json.load(open(f'{tr}/{fn}')); cols = {}
    kept_pts = tot_pts = 0; maxgap_all = 0
    for cid, c in d['collections'].items():
        ids = att.get((fn, c['name']), {})
        pts = {k: v for k, v in c['points'].items() if int(k) in ids}
        tot_pts += len(c['points'])
        if len(pts) < 2:
            print(f'  {fn} {c["name"]}: {len(pts)} attached of {len(c["points"])} -> dropped'); continue
        for k, v in pts.items():  # sanity: dump zyx == json p reversed
            z, y, x = ids[int(k)]['zyx']
            assert abs(x - v['p'][0]) + abs(y - v['p'][1]) + abs(z - v['p'][2]) < 1e-2, (c['name'], k)
        order = sorted(pts, key=int); th = [theta(pts[k]['p']) for k in order]
        gaps = [abs((b - a + math.pi) % (2 * math.pi) - math.pi) for a, b in zip(th, th[1:])]
        mg = max(gaps) if gaps else 0; maxgap_all = max(maxgap_all, mg)
        cc = dict(c); cc['points'] = pts; cols[cid] = cc; kept_pts += len(pts)
        if mg > math.radians(90):
            print(f'  WARNING {fn} {c["name"]}: max theta gap {math.degrees(mg):.0f} deg')
    dd = dict(d); dd['collections'] = cols
    json.dump(dd, open(f'{out}/{fn}', 'w'))
    print(f'{fn}: kept {len(cols)}/{len(d["collections"])} collections, {kept_pts}/{tot_pts} points; '
          f'max consecutive theta gap {math.degrees(maxgap_all):.1f} deg')
