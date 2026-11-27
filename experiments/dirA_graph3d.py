"""Direction A, 3-D version: one integer problem over a stack of solved slices.

Nodes are (slice, skeleton fragment).  Edges:
* gap edges inside each slice (local, offsets from that slice's LS field);
* fibre edges: every fibre sample is assigned to the nearest solved slice within `fiber_dz` and snapped
  to a fragment there; consecutive snapped samples of one fibre on different nodes are "same sheet"
  (offset = branch-cut correction from the continuous angle travelled).  Horizontal fibres give
  long in-slice links, vertical fibres link slices;
* optional overlap edges between neighbouring slices (fragment pixels within `overlap_r` of a fragment
  pixel of the next slice): the multi-z consistency of the sheets themselves (no fibres needed);
* the weak prior to the rounded LS level of each node.

Solved by the same exact L1 LP (dirA_fiber_graph.solve_l1); each slice is then reconstructed with the
same membrane correction.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from winding_auto.fragments import fragment_labels
from dirA_fiber_graph import gap_edges, _aggregate, solve_l1, solve_l1_mcf, membrane_fill, _wrap, TWO_PI


def build_slice(u_ls, mask, nx, ny, umb, sense, p, device="cuda"):
    lab, n = fragment_labels(mask, umb, int(p.get("fragment_min_len", 6)))
    yy, xx = np.nonzero(lab)
    th = np.arctan2(yy - umb[0], xx - umb[1])
    w_px = u_ls[yy, xx] + sense * th / TWO_PI
    Lp = lab[yy, xx]
    order = np.argsort(Lp, kind="stable")
    b = np.searchsorted(Lp[order], np.arange(n + 2))
    prior = np.zeros(n + 1)
    for f in range(1, n + 1):
        s = w_px[order[b[f]:b[f + 1]]]
        if s.size:
            prior[f] = np.median(s)
    Eg = gap_edges(lab, n, u_ls, nx, ny, umb, sense, p, device=device) if (n >= 2 and p.get("use_gap", True)) else np.zeros((0, 4))
    dist, idx = ndi.distance_transform_edt(lab == 0, return_indices=True)
    dist = dist.astype(np.float32); idx = idx.astype(np.int32)
    return dict(lab=lab, n=n, prior=prior, Eg=Eg, dist=dist, idx=idx, umb=np.asarray(umb), yy=yy, xx=xx, w_px=w_px, Lp=Lp)


def fiber_edges_3d(S, zs, fib, sense, p):
    """Fibre edges between global node ids (offset arrays give each slice's first id)."""
    zs = np.asarray(zs, float)
    P, F, Sg = fib["points"], fib["fiber"], fib["segment"]
    if p.get("fiber_families") is not None:
        fam_of = dict(zip(fib["ids"].tolist(), fib["family"].tolist()))
        good = np.array([fam_of.get(int(i), "") in p["fiber_families"] for i in fib["ids"]])
        keep = np.isin(F, fib["ids"][good])
        P, F, Sg = P[keep], F[keep], Sg[keep]
    dz = float(p.get("fiber_dz", 3.0))
    k = np.clip(np.searchsorted(zs, P[:, 0]), 1, len(zs) - 1) if len(zs) > 1 else np.zeros(len(P), int)
    if len(zs) > 1:
        k = np.where(np.abs(zs[k - 1] - P[:, 0]) <= np.abs(zs[k] - P[:, 0]), k - 1, k)
    near = np.abs(zs[k] - P[:, 0]) <= dz
    off = np.cumsum([0] + [s["n"] + 1 for s in S])
    node = np.zeros(len(P), np.int64)
    th = np.zeros(len(P))
    syx = np.zeros((len(P), 2))
    snap = float(p.get("fiber_snap", 2.0))
    for i, s in enumerate(S):
        m = near & (k == i)
        if not m.any():
            continue
        H, W = s["lab"].shape
        iy = np.clip(np.rint(P[m, 1]).astype(int), 0, H - 1); ix = np.clip(np.rint(P[m, 2]).astype(int), 0, W - 1)
        d = s["dist"][iy, ix]
        L = s["lab"][s["idx"][0][iy, ix], s["idx"][1][iy, ix]]
        L = np.where(d <= snap, L, 0)
        node[m] = np.where(L > 0, off[i] + L, 0)
        syx[m, 0] = s["idx"][0][iy, ix]; syx[m, 1] = s["idx"][1][iy, ix]
        th[m] = np.arctan2(P[m, 1] - s["umb"][0], P[m, 2] - s["umb"][1])
    # continuous angle along each fibre run (all samples, also the unsnapped ones)
    th_all = np.zeros(len(P))
    for i, s in enumerate(S):
        m = k == i
        th_all[m] = np.arctan2(P[m, 1] - s["umb"][0], P[m, 2] - s["umb"][1])
    run = F * 1000 + Sg
    step = np.concatenate([[0.0], _wrap(np.diff(th_all))])
    step[np.concatenate([[True], run[1:] != run[:-1]])] = 0.0
    cth = np.cumsum(step)
    min_run = int(p.get("fiber_min_run", 4))
    if min_run > 1:
        brk = np.concatenate([[True], (node[1:] != node[:-1]) | (run[1:] != run[:-1])])
        rs = np.cumsum(brk) - 1
        node = np.where(np.bincount(rs)[rs] >= min_run, node, 0)
    sn = np.flatnonzero(node > 0)
    if len(sn) < 2:
        return np.zeros((0, 4)), off, {}
    i0, i1 = sn[:-1], sn[1:]
    sep = np.hypot(*(syx[i1] - syx[i0]).T)
    travel = np.hypot(*(P[i1, 1:] - P[i0, 1:]).T)
    geo = sep <= travel + float(p.get("fiber_sep_slack", 2.0))
    m = (run[i0] == run[i1]) & ((i1 - i0) <= int(p.get("fiber_max_gap_3d", 60))) & (node[i0] != node[i1]) & geo
    o = sense * ((th_all[i1[m]] - th_all[i0[m]]) - (cth[i1[m]] - cth[i0[m]])) / TWO_PI
    E = np.stack([node[i0[m]], node[i1[m]], np.round(o), np.ones(m.sum())], 1)
    same_slice = (k[i0[m]] == k[i1[m]])
    info = {"fiber_raw_edges": int(m.sum()), "fiber_raw_inslice": int(same_slice.sum()), "snapped_frac": float((node[near] > 0).mean()) if near.any() else 0.0}
    nn = int(off[-1])
    return (_aggregate(E, nn, float(p.get("fiber_min_share", 0.6))) if len(E) else np.zeros((0, 4))), off, info


def overlap_edges(S, off, p):
    """Same-w edges between fragments of neighbouring slices that overlap in (y, x)."""
    r = float(p.get("overlap_r", 1.0))
    E = []
    for i in range(len(S) - 1):
        A, B = S[i], S[i + 1]
        if A["n"] == 0 or B["n"] == 0:
            continue
        d = B["dist"][A["yy"], A["xx"]]
        ok = d <= r
        lb = B["lab"][B["idx"][0][A["yy"][ok], A["xx"][ok]], B["idx"][1][A["yy"][ok], A["xx"][ok]]]
        la = A["Lp"][ok]
        E.append(np.stack([off[i] + la, off[i + 1] + lb, np.zeros(len(la)), np.ones(len(la))], 1))
    if not E:
        return np.zeros((0, 4))
    E = np.concatenate(E)
    return _aggregate(E, int(off[-1]), float(p.get("overlap_min_share", 0.7)))


def refine_stack(us, feats, zs, fib, sense, p, device="cuda", log=print):
    S = [build_slice(u, f.surface, f.nx, f.ny, f.umb_yx, sense, p, device) for u, f in zip(us, feats)]
    Ef, off, info = fiber_edges_3d(S, zs, fib, sense, p) if fib is not None else (np.zeros((0, 4)), np.cumsum([0] + [s["n"] + 1 for s in S]), {})
    Eg = np.concatenate([np.c_[s["Eg"][:, :2] + off[i], s["Eg"][:, 2:]] for i, s in enumerate(S) if len(s["Eg"])]) if any(len(s["Eg"]) for s in S) else np.zeros((0, 4))
    Eg[:, 3] *= float(p.get("gap_weight", 1.0))
    Eo = overlap_edges(S, off, p) if p.get("use_overlap", False) else np.zeros((0, 4))
    Eo[:, 3] = float(p.get("overlap_weight", 1.0)) * np.minimum(Eo[:, 3], float(p.get("overlap_cap", 50.0))) if len(Eo) else Eo[:, 3]
    if len(Ef):
        Ef[:, 3] = float(p.get("fiber_weight", 5.0)) * np.minimum(Ef[:, 3], float(p.get("fiber_cap", 20.0)))
    prior = np.concatenate([s["prior"] for s in S])
    # the prior of slice i is in its own gauge (slices are aligned only up to a constant); fibre and
    # overlap edges across slices assume the gauges agree, which holds after _align_slices to < 0.5
    E = np.concatenate([Eg, Ef, Eo])
    info.update(nodes=int(off[-1]), gap_edges=len(Eg), fiber_edges=len(Ef), overlap_edges=len(Eo))
    if len(Ef):
        r0 = prior[Ef[:, 1].astype(int)] - prior[Ef[:, 0].astype(int)] - Ef[:, 2]
        info["fiber_vs_ls_agree"] = float(np.mean(np.abs(r0) < 0.5))
    solver = solve_l1_mcf if p.get("solver", "mcf") == "mcf" else solve_l1
    x = solver(int(off[-1]) - 1, E, prior, float(p.get("prior_l1_weight", 0.05)))
    r = x[E[:, 1].astype(int)] - x[E[:, 0].astype(int)] - E[:, 2]
    info["violated_gap"] = float(np.mean(np.abs(r[:len(Eg)]) > 0.5)) if len(Eg) else 0.0
    info["violated_fiber"] = float(np.mean(np.abs(r[len(Eg):len(Eg) + len(Ef)]) > 0.5)) if len(Ef) else 0.0
    touched = np.zeros(int(off[-1]) + 1, bool); touched[E[:, 0].astype(int)] = True; touched[E[:, 1].astype(int)] = True
    out = []
    for i, (u, s) in enumerate(zip(us, S)):
        H, W = s["lab"].shape
        xs = x[off[i]:off[i] + s["n"] + 1]
        on = (s["lab"] > 0) & touched[off[i]:off[i] + s["n"] + 1][s["lab"]]
        corr = np.zeros((H, W), np.float32)
        corr[s["yy"], s["xx"]] = xs[s["Lp"]] - s["w_px"]
        c, dist = membrane_fill(corr, on, None, iters=int(p.get("membrane_iters", 300)), device=device)
        c = np.where(dist > float(p.get("max_fill_dist", 60.0)), 0.0, c)
        out.append((u + c).astype(np.float32))
    if log:
        log("  stack " + str({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()}))
    return out, info
