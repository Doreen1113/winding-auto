"""Merge point-collection JSON files (renumbering collection and point ids)."""
import json, sys
out, srcs = sys.argv[1], sys.argv[2:]
doc = {"vc_pointcollections_json_version": "1", "collections": {}}
cid = pid = 1
for s in srcs:
    for c in json.load(open(s))["collections"].values():
        pts = {}
        for p in sorted(c.get("points", {}), key=int):
            pts[str(pid)] = c["points"][p]; pid += 1
        c = dict(c); c["points"] = pts
        doc["collections"][str(cid)] = c; cid += 1
json.dump(doc, open(out, "w"))
print(f"{out}: {cid - 1} collections, {pid - 1} points")
