"""Check downloaded tifxyz patches (x/y/z.tif readable, same shape); remove broken files so a re-run
of merge_get_patches.sh fetches them again.  Symlinked (reused) patches are not touched.
    python experiments/merge_check_patches.py <patch_dir> <list>"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import tifffile

D, L = sys.argv[1], sys.argv[2]
names = [l.strip() for l in open(L) if l.strip()]


def check(n):
    p = os.path.join(D, n)
    if os.path.islink(p):
        return n, "ok"
    shapes = []
    for f in ("x.tif", "y.tif", "z.tif"):
        fp = os.path.join(p, f)
        try:
            shapes.append(tifffile.imread(fp).shape)
        except Exception:
            if os.path.exists(fp):
                os.remove(fp)
            return n, "bad"
    return n, "ok" if len(set(shapes)) == 1 else "bad"


with ThreadPoolExecutor(16) as ex:
    res = list(ex.map(check, names))
bad = [n for n, s in res if s != "ok"]
print(f"{len(names) - len(bad)} ok, {len(bad)} bad")
for n in bad[:20]:
    print("  bad", n)
