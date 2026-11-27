"""Patch-level certification of automatic winding constraints ("patch vote").

Why: with verified/graph patches in the fit, every point collection with >= 2 points within 2.5
voxels of patches becomes a *cross-patch* collection, and its winding differences move whole patches
(rel_winding loss, weight 5, L1).  A short automatic chain that is off by one where two sheets are
merged in the mask then shifts entire patches.  Many independent automatic chains (other rays, other
slices) cross the same pair of patches, so their claims can be pooled and checked against each other.

What: from the fitter's own attachment (experiments/merge_dump_attach.py), every automatic
cross-patch collection gives claims "patch B is d windings outside patch A" for consecutive patches
along the chain.  Claims are pooled per patch pair, integer potentials are assigned per connected
component of the patch graph greedily from the best-supported pairs (weighted union-find; this is a
robust cycle-consistency solve), refined by local voting, and each collection is kept only if all its
claims agree with the potentials (and, in strict mode, every claim is backed by >= min_votes
independent agreeing votes).  A merge-risk gate on the chain geometry (step length vs. the local
median step of neighbouring automatic chains in the same slice) optionally drops chains that step
over a likely merged / missing sheet.

    python experiments/merge_patch_vote.py --attach attach.json --auto-dir <export_dir> --out <dir> \
        [--mode lenient|strict|noxp|none] [--min-votes 2] [--min-agree 0.75] [--spacing-gate 0.6 1.5]
          [--human-attach attach_with_humans.json  (dev only: score claims against human chains)]
"""
import argparse
import collections
import json
import os

import numpy as np
from scipy.spatial import cKDTree


def load_claims(rows, group=None):
    """Per collection: list of (patch_a, patch_b, d) for consecutive attached patches, plus a flag for
    internal inconsistency (one patch holding points with different winding annotations)."""
    out = {}
    for r in rows:
        if group is not None and not r["group"].startswith(group):
            continue
        pts = sorted(r["attached"], key=lambda p: p["id"])
        by, order = collections.OrderedDict(), []
        for p in pts:
            if p["patch"] not in by:
                by[p["patch"]] = []
                order.append(p["patch"])
            by[p["patch"]].append(p["w"])
        bad = any(max(v) - min(v) > 1e-6 for v in by.values())
        cl = [(a, b, by[b][0] - by[a][0]) for a, b in zip(order, order[1:])]
        out[r["name"]] = (cl, bad)
    return out


class DSU:
    """Union-find with integer offsets: pot(x) = pot(root) + off(x)."""

    def __init__(self):
        self.parent, self.off = {}, {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x], self.off[x] = x, 0
            return x, 0
        path, y = [], x
        while self.parent[y] != y:
            path.append(y)
            y = self.parent[y]
        root, acc = y, 0
        for node in reversed(path):          # nearest-to-root first
            acc += self.off[node]
            self.parent[node], self.off[node] = root, acc
        return root, (self.off[x] if path else 0)

    def pot(self, x):
        r, o = self.find(x)
        return r, o

    def union(self, a, b, d):
        """Impose pot(b) - pot(a) = d; return False if already in one set and inconsistent."""
        ra, oa = self.find(a)
        rb, ob = self.find(b)
        if ra == rb:
            return ob - oa == d
        # pot(b) = pot(rb) + ob ; want pot(rb) = pot(ra) + oa + d - ob
        self.parent[rb], self.off[rb] = ra, oa + d - ob
        return True


def solve(claims_by_pcl, w_by_pcl=None, refine_iters=5):
    votes = collections.defaultdict(collections.Counter)   # (a, b) with a < b -> Counter(d)
    for name, (cl, bad) in claims_by_pcl.items():
        if bad:
            continue
        w = 1.0 if w_by_pcl is None else w_by_pcl.get(name, 1.0)
        for a, b, d in cl:
            if a == b:
                continue
            if a > b:
                a, b, d = b, a, -d
            votes[(a, b)][int(round(d))] += w
    edges = []
    for (a, b), c in votes.items():
        (d, n), = c.most_common(1)
        tot = sum(c.values())
        edges.append((n - (tot - n), n, tot, a, b, d))
    edges.sort(key=lambda e: (-e[0], -e[1]))
    dsu = DSU()
    for margin, n, tot, a, b, d in edges:
        if margin <= 0:
            continue
        dsu.union(a, b, d)
    nodes = {x for e in edges for x in (e[3], e[4])}
    pot = {}
    for x in sorted(nodes):
        r, o = dsu.pot(x)
        pot[x] = (r, o)
    # local refinement: move a node's potential to the value most neighbours vote for
    nbr = collections.defaultdict(list)
    for (a, b), c in votes.items():
        for d, n in c.items():
            nbr[a].append((b, d, n))      # pot(b) - pot(a) = d  ->  pot(a) = pot(b) - d
            nbr[b].append((a, -d, n))
    for _ in range(refine_iters):
        changed = 0
        for x in sorted(nodes):
            r, o = pot[x]
            sc = collections.Counter()
            for y, d, n in nbr[x]:
                ry, oy = pot[y]
                if ry == r:
                    sc[oy - d] += n
            if sc:
                best, nb = sc.most_common(1)[0]
                if best != o and nb > sc.get(o, 0):
                    pot[x] = (r, best)
                    changed += 1
        if not changed:
            break
    return votes, pot


def consistent(pot, a, b, d):
    if a not in pot or b not in pot:
        return False
    ra, oa = pot[a]
    rb, ob = pot[b]
    return ra == rb and ob - oa == int(round(d))


def chain_steps(doc):
    """Per relative collection: points (z, y, x) and consecutive step lengths."""
    out = {}
    for c in doc["collections"].values():
        P = [c["points"][k]["p"] for k in sorted(c["points"], key=int)]
        P = np.array(P, float)  # (x, y, z)
        out[c["name"]] = P
    return out


def spacing_ratios(rel_pts):
    """Step length of each relative chain step divided by the median step of automatic chains within
    80 voxels in the same slice (robust local pitch)."""
    mids, steps, owners = [], [], []
    for name, P in rel_pts.items():
        if len(P) < 2:
            continue
        s = np.linalg.norm(np.diff(P, axis=0), axis=1)
        m = 0.5 * (P[1:] + P[:-1])
        mids.append(m); steps.append(s); owners += [name] * len(s)
    mids = np.concatenate(mids); steps = np.concatenate(steps)
    ratios = np.empty_like(steps)
    for z in np.unique(mids[:, 2]):
        sel = np.flatnonzero(mids[:, 2] == z)
        t = cKDTree(mids[sel, :2])
        nb = t.query_ball_point(mids[sel, :2], r=80.0)
        for i, ids in zip(sel, nb):
            ratios[i] = steps[i] / max(np.median(steps[sel[ids]]), 1e-6)
    per = collections.defaultdict(list)
    for o, r in zip(owners, ratios):
        per[o].append(float(r))
    return per, ratios


def human_truth(human_rows):
    """Potentials implied by human cross-patch chains (assumed correct), for scoring on dev only."""
    cl = load_claims(human_rows)
    dsu, conflicts = DSU(), 0
    for name, (c, bad) in cl.items():
        for a, b, d in c:
            if a != b and not dsu.union(a, b, int(round(d))):
                conflicts += 1
    return dsu, conflicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attach", required=True)
    ap.add_argument("--auto-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="lenient", choices=["lenient", "strict", "noxp", "none"])
    ap.add_argument("--group", default="drawn_control_points", help="sampling group of the automatic collections")
    ap.add_argument("--min-votes", type=int, default=2)
    ap.add_argument("--min-agree", type=float, default=0.75)
    ap.add_argument("--spacing-gate", nargs=2, type=float, default=None)
    ap.add_argument("--human-attach", default=None)
    ap.add_argument("--relabel", nargs=2, type=float, default=None,
                    help="relative steps whose spacing ratio lies in [lo, hi] count 2 windings (merged sheet)")
    ap.add_argument("--las-steps", default=None, help="experiments/merge_lasagna_steps.py output")
    ap.add_argument("--entry-gate", default=None, choices=["mask", "las", "agree", "merge2", "skip", "mask2", "las2"],
                    help="drop relative chains with a step whose sheet-entry counts (merge_lasagna_steps.py) are "
                         "suspicious: mask: mask entries != 1; las: Lasagna entries != 1; agree: either != 1; "
                         "merge2: both >= 2 (a sheet the field merged); skip: mask or Lasagna >= 2")
    ap.add_argument("--entry-relabel", action="store_true",
                    help="steps where mask and Lasagna both count 2 entries count 2 windings")
    ap.add_argument("--las-mode", default="none", choices=["none", "gate", "relabel"],
                    help="gate: drop chains with a step that has interior Lasagna sheets; "
                         "relabel: such a step counts 1 + (interior Lasagna sheets) windings")
    a = ap.parse_args()

    D = json.load(open(a.attach))
    claims = load_claims(D["cross_patch"], a.group)
    rel = json.load(open(os.path.join(a.auto_dir, "relative_windings.json")))
    same = json.load(open(os.path.join(a.auto_dir, "same_windings.json")))
    rel_pts = chain_steps(rel)
    stats = {"auto_cross_patch": len(claims), "internally_inconsistent": sum(b for _, b in claims.values())}

    drop = set()
    per, ratios = spacing_ratios(rel_pts)
    las = json.load(open(a.las_steps)) if a.las_steps else None
    if las is not None and a.entry_gate is not None:
        def bad_step(m, l):
            return {"mask": m != 1, "las": l != 1, "agree": m != 1 or l != 1,
                    "merge2": m >= 2 and l >= 2, "skip": m >= 2 or l >= 2,
                    "mask2": m >= 2, "las2": l >= 2}[a.entry_gate]
        g = {n for n, v in las.items()
             if any(bad_step(m, l) and not (a.entry_relabel and m == 2 and l == 2)
                    for m, l in zip(v["e_mask"], v["e_las"]))}
        stats["entry_gated_relative"] = len(g)
        stats["entry_gated_cross_patch"] = len(g & set(claims))
        drop |= g
    if las is not None and a.las_mode == "gate":
        g = {n for n, v in las.items() if max(v["n_las"], default=0) >= 1}
        stats["las_gated_relative"] = len(g)
        stats["las_gated_cross_patch"] = len(g & set(claims))
        drop |= g
    if a.relabel is not None or (las is not None and (a.las_mode == "relabel" or a.entry_relabel)):
        lo, hi = a.relabel if a.relabel is not None else (np.inf, np.inf)
        relab = {}
        for c in rel["collections"].values():
            r = per.get(c["name"], [])
            inc = [2.0 if lo <= x <= hi else 1.0 for x in r]
            if las is not None and a.las_mode == "relabel" and c["name"] in las:
                inc = [1.0 + min(n, 1) for n in las[c["name"]]["n_las"]]
            if las is not None and a.entry_relabel and c["name"] in las:
                v = las[c["name"]]
                inc = [2.0 if (m == 2 and l == 2) else 1.0 for m, l in zip(v["e_mask"], v["e_las"])]
            if any(v > 1.0 for v in inc):
                ks = sorted(c["points"], key=int)
                w = np.concatenate([[1.0], 1.0 + np.cumsum(inc)])
                for k, wk in zip(ks, w):
                    c["points"][k]["wind_a"] = float(wk)
                relab[c["name"]] = w
        stats["relabelled_relative"] = len(relab)
        # recompute the claims of relabelled cross-patch chains from chain positions
        for r_ in D["cross_patch"]:
            if r_["name"] in relab:
                P = rel_pts[r_["name"]][:, ::-1]          # (z, y, x)
                for p in r_["attached"]:
                    i = int(np.argmin(np.linalg.norm(P - np.array(p["zyx"]), axis=1)))
                    p["w"] = float(relab[r_["name"]][i])
        claims = load_claims(D["cross_patch"], a.group)
    if a.spacing_gate is not None:
        lo, hi = a.spacing_gate
        gated = {n for n, r in per.items() if min(r) < lo or max(r) > hi}
        stats["spacing_ratio_quantiles"] = np.quantile(ratios, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(3).tolist()
        stats["spacing_gated_relative"] = len(gated)
        stats["spacing_gated_cross_patch"] = len(gated & set(claims))
        drop |= gated
    kept_claims = {n: v for n, v in claims.items() if n not in drop}

    votes, pot = solve(kept_claims)
    stats["patch_pairs"] = len(votes)
    stats["patches"] = len(pot)
    n_cons = n_ver = n_tot = 0
    for name, (cl, bad) in kept_claims.items():
        ok_all, ver_all = not bad, not bad
        for x, y, d in cl:
            if x == y:
                continue
            n_tot += 1
            ok = consistent(pot, x, y, d)
            key, dd = ((x, y), int(round(d))) if x < y else ((y, x), -int(round(d)))
            c = votes[key]
            ver = ok and c[dd] >= a.min_votes and c[dd] / sum(c.values()) >= a.min_agree
            n_cons += ok; n_ver += ver
            ok_all &= ok; ver_all &= ver
        if a.mode == "noxp":
            drop.add(name)
        elif a.mode == "lenient" and not ok_all:
            drop.add(name)
        elif a.mode == "strict" and not ver_all:
            drop.add(name)
    if a.mode == "noxp":
        drop |= set(claims)
    stats.update(claims_total=n_tot, claims_consistent=n_cons, claims_verified=n_ver)

    if a.human_attach:
        H = json.load(open(a.human_attach))
        hrows = [r for r in H["cross_patch"] if not r["group"].startswith(a.group)]
        hdsu, hconf = human_truth(hrows)
        stats["human_truth_conflicts"] = hconf

        def score(names):
            ok = n = 0; errs = collections.Counter()
            for nm in names:
                for x, y, d in claims[nm][0]:
                    if x == y or x not in hdsu.parent or y not in hdsu.parent:
                        continue
                    rx, ox = hdsu.pot(x); ry, oy = hdsu.pot(y)
                    if rx != ry:
                        continue
                    n += 1; e = int(round(d)) - (oy - ox); ok += e == 0; errs[e] += 1
            return {"n": n, "acc": ok / max(n, 1), "err_hist": dict(sorted(errs.items()))}
        stats["dev_claims_all"] = score(claims)
        stats["dev_claims_kept"] = score([n for n in claims if n not in drop])
        stats["dev_claims_dropped"] = score([n for n in claims if n in drop])

    os.makedirs(a.out, exist_ok=True)
    for doc, fn in ((rel, "relative_windings.json"), (same, "same_windings.json")):
        cols = {k: c for k, c in doc["collections"].items() if c["name"] not in drop}
        stats[f"kept_{fn[:-5]}"] = len(cols)
        stats[f"dropped_{fn[:-5]}"] = len(doc["collections"]) - len(cols)
        json.dump({"vc_pointcollections_json_version": "1", "collections": cols}, open(os.path.join(a.out, fn), "w"))
    stats["args"] = vars(a)
    json.dump(stats, open(os.path.join(a.out, "vote_stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
