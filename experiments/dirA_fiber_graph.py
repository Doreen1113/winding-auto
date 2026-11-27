"""Direction A: global integer winding consistency of one slice from skeleton fragments, local gap
edges and long-range fibre evidence.

Nodes are skeleton fragments of the sheet mask (``winding_auto.fragments.fragment_labels``: cut at
junctions and at the branch cut, so w is constant on each one).  Edges:

* gap edges (local): rays along the oriented normal from fragment A to the next fragment B, with the
  integer offset read from the least-squares field across that one gap (as in ``refine_slice``);
* fibre edges (long range): consecutive samples of one fibre that snap to fragments A then B say
  "same sheet", i.e. offset 0 (plus the branch-cut correction);
* a weak prior pulling every fragment to the rounded LS level.

The integer offsets are solved by L1 minimisation.  Its constraint matrix (node incidence plus
slack identities) is totally unimodular, so with integer right-hand sides the LP optimum found by
HiGHS is integral: this is the exact robust (L1 / minimum-weight-violation) solution, no rounding.

Reconstruction keeps the least-squares field between sheets: the correction c = w_int - w_ls is
known on fragment pixels; it is spread to the rest of the slice by nearest-fragment fill plus a
membrane smoothing, and u_new = u_ls + c.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy import ndimage as ndi

from winding_auto.fragments import fragment_labels, cast_to_labels

TWO_PI = 2 * np.pi


def _wrap(a):
    return (a + np.pi) % TWO_PI - np.pi


def gap_edges(lab, n, u_ls, nx, ny, umb, sense, p, device="cuda"):
    """(a, b, offset, weight) of normal rays between fragments, offsets from the LS field."""
    H, W = lab.shape
    yy, xx = np.nonzero(lab)
    theta_px = np.arctan2(yy - umb[0], xx - umb[1])
    sel = np.arange(0, len(yy), int(p.get("fragment_ray_stride", 2)))
    orig = np.stack([yy[sel], xx[sel]], 1)
    lab_lo, d_lo, lab_hi, d_hi = cast_to_labels(lab, nx, ny, float(p["max_spacing"]), device=device, origins=orig)
    A = lab[orig[:, 0], orig[:, 1]]
    th_a = theta_px[sel]
    ua = u_ls[orig[:, 0], orig[:, 1]]
    E = []
    for B, d, sgn in ((lab_hi, d_hi, 1.0), (lab_lo, d_lo, -1.0)):
        ok = (B > 0) & np.isfinite(d) & (d >= float(p["min_spacing"])) & (d <= float(p["max_spacing"]))
        if not ok.any():
            continue
        hy = np.clip(orig[ok, 0] + sgn * d[ok] * ny[orig[ok, 0], orig[ok, 1]], 0, H - 1)
        hx = np.clip(orig[ok, 1] + sgn * d[ok] * nx[orig[ok, 0], orig[ok, 1]], 0, W - 1)
        th_b = np.arctan2(hy - umb[0], hx - umb[1])
        ub = ndi.map_coordinates(u_ls, [hy, hx], order=1, mode="nearest")
        dth_raw = th_b - th_a[ok]
        dw = (ub - ua[ok]) + sense * _wrap(dth_raw) / TWO_PI
        k = np.round(dw)
        good = (k != 0) & (np.abs(dw - k) < float(p.get("fragment_round_tol", 0.35)))
        cut = sense * (dth_raw - _wrap(dth_raw)) / TWO_PI
        E.append(np.stack([A[ok][good], B[ok][good], (k + cut)[good]], 1))
    if not E:
        return np.zeros((0, 4))
    return _aggregate(np.concatenate(E), n, float(p.get("fragment_min_share", 0.6)))


def _aggregate(E, n, min_share):
    """Merge parallel edges: per node pair keep the majority offset, weight = count * share."""
    a = E[:, 0].astype(np.int64); b = E[:, 1].astype(np.int64); o = np.round(E[:, 2]).astype(np.int64)
    w = E[:, 3] if E.shape[1] > 3 else np.ones(len(E))
    keep = a != b
    a, b, o, w = a[keep], b[keep], o[keep], w[keep]
    if len(a) == 0:
        return np.zeros((0, 4))
    swap = a > b
    a2 = np.where(swap, b, a); b2 = np.where(swap, a, b); o2 = np.where(swap, -o, o)
    key = (a2 * (n + 1) + b2) * 64 + (np.clip(o2, -31, 31) + 32)
    uk, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv, weights=w)
    ea = (uk // 64) // (n + 1); eb = (uk // 64) % (n + 1); eo = (uk % 64 - 32).astype(np.float64)
    pair = ea * (n + 1) + eb
    up, pinv = np.unique(pair, return_inverse=True)
    tot = np.bincount(pinv, weights=cnt)
    order = np.lexsort((-cnt, pair))
    first = np.ones(len(order), bool); first[1:] = pair[order][1:] != pair[order][:-1]
    pick = order[first]
    share = cnt[pick] / tot[pinv[pick]]
    m = share >= min_share
    pick = pick[m]
    return np.stack([ea[pick], eb[pick], eo[pick], cnt[pick] * share[m]], 1)


def fiber_edges(lab, n, fib_yx, fib_id, umb, sense, p, dist=None, idx=None):
    """Same-sheet edges from fibre samples (already restricted to this slice's z window).

    fib_yx: (m, 2) samples in band array coordinates, ordered along each fibre; fib_id: (m,) fibre
    (and run) identifier.  Returns aggregated (a, b, offset, weight) and diagnostics.
    """
    H, W = lab.shape
    if len(fib_yx) == 0:
        return np.zeros((0, 4)), {}
    if dist is None:
        dist, idx = ndi.distance_transform_edt(lab == 0, return_indices=True)
    iy = np.clip(np.rint(fib_yx[:, 0]).astype(int), 0, H - 1)
    ix = np.clip(np.rint(fib_yx[:, 1]).astype(int), 0, W - 1)
    d = dist[iy, ix]
    sy, sx = idx[0][iy, ix], idx[1][iy, ix]
    L = np.where(d <= float(p.get("fiber_snap", 2.0)), lab[sy, sx], 0)
    th = np.arctan2(fib_yx[:, 0] - umb[0], fib_yx[:, 1] - umb[1])
    max_gap = int(p.get("fiber_max_gap", 30))     # samples between two snapped samples (0.5 vox each)
    E = []
    # walk each fibre: consecutive snapped samples with different labels -> edge
    # a fibre lying between two sheets snaps alternately to both; keep only labels held for at least
    # `fiber_min_run` consecutive samples of the same fibre run
    min_run = int(p.get("fiber_min_run", 4))
    if min_run > 1 and len(L):
        brk = np.concatenate([[True], (L[1:] != L[:-1]) | (fib_id[1:] != fib_id[:-1])])
        rs = np.cumsum(brk) - 1
        rl = np.bincount(rs)
        L = np.where(rl[rs] >= min_run, L, 0)
    snapped = np.flatnonzero(L > 0)
    if len(snapped) < 2:
        return np.zeros((0, 4)), {"snapped": float((L > 0).mean())}
    i0, i1 = snapped[:-1], snapped[1:]
    same_fib = fib_id[i0] == fib_id[i1]
    close = (i1 - i0) <= max_gap
    diff = L[i0] != L[i1]
    # the snapped skeleton pixels must not be further apart than the fibre travelled (+ slack): a
    # jump across the gap to the next sheet is a snapping artefact, not a same-sheet link
    pa = np.stack([sy[i0], sx[i0]], 1); pb = np.stack([sy[i1], sx[i1]], 1)
    sep = np.hypot(*(pb - pa).T)
    travel = np.hypot(*(fib_yx[i1] - fib_yx[i0]).T)
    geo = sep <= travel + float(p.get("fiber_sep_slack", 2.0))
    m = same_fib & close & diff & geo
    # cumulative theta along the fibre between the two samples (sum of wrapped steps)
    dth_step = np.concatenate([[0.0], _wrap(np.diff(th))])
    cth = np.cumsum(dth_step)
    dth_raw_cont = cth[i1[m]] - cth[i0[m]]                    # continuous angle travelled
    # fragment-frame offset: w_B - w_A = sense * ((th_B - th_A) - continuous) / 2pi
    o = sense * ((th[i1[m]] - th[i0[m]]) - dth_raw_cont) / TWO_PI
    E = np.stack([L[i0[m]], L[i1[m]], np.round(o), np.ones(m.sum())], 1)
    info = {"snapped": float((L > 0).mean()), "raw_edges": int(m.sum()), "rejected_geo": int((same_fib & close & diff & ~geo).sum())}
    agg = _aggregate(E, n, float(p.get("fiber_min_share", 0.6))) if len(E) else np.zeros((0, 4))
    return agg, info


def solve_l1(n_nodes, edges, prior, prior_w, fixed_int=True):
    """min sum_e w_e |x_b - x_a - o_e| + sum_f prior_w |x_f - round(prior_f)| (LP, TU -> integral)."""
    from scipy.optimize import linprog
    a = edges[:, 0].astype(np.int64); b = edges[:, 1].astype(np.int64)
    o = edges[:, 2]; w = edges[:, 3]
    nodes = np.unique(np.concatenate([a, b]))
    remap = -np.ones(n_nodes + 1, np.int64); remap[nodes] = np.arange(len(nodes))
    a, b = remap[a], remap[b]
    N, M = len(nodes), len(a)
    pr = np.round(prior[nodes])
    # variables: x (N), s+ (M), s- (M), t+ (N), t- (N)
    # x_b - x_a - s+ + s- = o ; x_f - t+ + t- = pr_f
    rows = np.concatenate([np.arange(M), np.arange(M), np.arange(M), np.arange(M),
                           M + np.arange(N), M + np.arange(N), M + np.arange(N)])
    cols = np.concatenate([b, a, N + np.arange(M), N + M + np.arange(M),
                           np.arange(N), N + 2 * M + np.arange(N), N + 2 * M + N + np.arange(N)])
    vals = np.concatenate([np.ones(M), -np.ones(M), -np.ones(M), np.ones(M), np.ones(N), -np.ones(N), np.ones(N)])
    Aeq = sp.csr_matrix((vals, (rows, cols)), shape=(M + N, N + 2 * M + 2 * N))
    beq = np.concatenate([o, pr])
    c = np.concatenate([np.zeros(N), w, w, np.full(N, prior_w), np.full(N, prior_w)])
    bounds = [(None, None)] * N + [(0, None)] * (2 * M + 2 * N)
    res = linprog(c, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    x = np.round(prior).astype(np.float64)
    if res.status == 0:
        x[nodes] = np.round(res.x[:N])
    else:
        raise RuntimeError(res.message)
    return x


def membrane_fill(corr_on, on, valid, iters=300, device="cuda"):
    """Spread a correction known on `on` pixels: nearest fill, then Jacobi membrane smoothing with the
    `on` pixels held fixed.  Returns a float32 (H, W) field."""
    import torch
    d, (iy, ix) = ndi.distance_transform_edt(~on, return_indices=True)
    c0 = corr_on[iy, ix].astype(np.float32)
    c = torch.from_numpy(c0).to(device)
    fixed = torch.from_numpy(on).to(device)
    keep = torch.from_numpy(c0).to(device)
    for _ in range(iters):
        cp = torch.nn.functional.pad(c[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
        avg = 0.25 * (cp[:-2, 1:-1] + cp[2:, 1:-1] + cp[1:-1, :-2] + cp[1:-1, 2:])
        c = torch.where(fixed, keep, avg)
    return c.cpu().numpy(), d


def refine_with_fibers(u_ls, mask, nx, ny, umb, sense, valid, fib_yx, fib_id, p, device="cuda", log=None,
                       return_debug=False):
    """Return (u_new, valid_new, conf_px, info)."""
    H, W = mask.shape
    lab, n = fragment_labels(mask, umb, int(p.get("fragment_min_len", 6)))
    info = {"fragments": int(n)}
    if n < 2:
        return u_ls, valid, np.ones((H, W), np.float32), info
    Ec = np.zeros((0, 4))
    if float(p.get("piece_len", 0)) > 0:
        lab, n, Ec = split_pieces(lab, n, umb, float(p["piece_len"]))
        Ec[:, 3] *= float(p.get("cont_weight", 1.0))
        info["pieces"] = int(n); info["cont_edges"] = len(Ec)
    yy, xx = np.nonzero(lab)
    theta_px = np.arctan2(yy - umb[0], xx - umb[1])
    w_px = u_ls[yy, xx] + sense * theta_px / TWO_PI
    Lp = lab[yy, xx]
    # fragment prior: median w_ls (LS level)
    order = np.argsort(Lp, kind="stable")
    bounds = np.searchsorted(Lp[order], np.arange(n + 2))
    w_prior = np.zeros(n + 1)
    for f in range(1, n + 1):
        seg = w_px[order[bounds[f]:bounds[f + 1]]]
        if seg.size:
            w_prior[f] = np.median(seg)
    Eg = gap_edges(lab, n, u_ls, nx, ny, umb, sense, p, device=device) if p.get("use_gap", True) else np.zeros((0, 4))
    Eg[:, 3] *= float(p.get("gap_weight", 1.0))
    Ef, finfo = fiber_edges(lab, n, fib_yx, fib_id, umb, sense, p)
    info.update(finfo)
    info["gap_edges"] = len(Eg); info["fiber_edges"] = len(Ef)
    # fibre edge diagnostics vs the LS field: does the LS field already agree with "same sheet"?
    if len(Ef):
        dws = w_prior[Ef[:, 1].astype(int)] - w_prior[Ef[:, 0].astype(int)] - Ef[:, 2]
        info["fiber_vs_ls_agree"] = float(np.mean(np.abs(dws) < 0.5))
        Ef = Ef.copy(); Ef[:, 3] = float(p.get("fiber_weight", 5.0)) * np.minimum(Ef[:, 3], float(p.get("fiber_cap", 20.0)))
    # LS-consistency edges along each fragment's neighbours are implicit in the prior; also add the LS
    # level difference of fragments touched by fibres? no: keep the model minimal
    E = np.concatenate([Eg, Ef]) if len(Ef) else Eg
    nEg = len(Eg)
    if len(Ec):
        E = np.concatenate([E, Ec])
    if len(E) == 0:
        return u_ls, valid, np.ones((H, W), np.float32), info
    x = (solve_l1_mcf if p.get("solver", "highs") == "mcf" else solve_l1)(n, E, w_prior, float(p.get("prior_l1_weight", 0.05)))
    r = x[E[:, 1].astype(int)] - x[E[:, 0].astype(int)] - E[:, 2]
    info["violated_gap"] = float(np.mean(np.abs(r[: len(Eg)]) > 0.5)) if len(Eg) else 0.0
    info["violated_fiber"] = float(np.mean(np.abs(r[len(Eg):len(Eg) + len(Ef)]) > 0.5)) if len(Ef) else 0.0
    if len(Ec):
        info["violated_cont"] = float(np.mean(np.abs(r[len(Eg) + len(Ef):]) > 0.5))
    # nodes not touched by any edge stay at round(prior): for those keep the LS field (no correction)
    touched = np.zeros(n + 1, bool); touched[E[:, 0].astype(int)] = True; touched[E[:, 1].astype(int)] = True
    mode = p.get("recon", "membrane")
    on = lab > 0
    if p.get("only_touched", True):
        on = on & touched[lab]
    corr = np.zeros((H, W), np.float32)
    # w_int - w_ls on fragment pixels (removes drift along fragments too)
    corr_px = x[Lp] - w_px
    if mode == "shift":                      # integer shift only: keep the LS shape on each fragment
        corr_px = x[Lp] - np.round(w_prior[Lp])
    corr[yy, xx] = corr_px
    c, dist = membrane_fill(corr, on, valid, iters=int(p.get("membrane_iters", 300)), device=device)
    far = dist > float(p.get("max_fill_dist", 60.0))
    c = np.where(far, 0.0, c)
    u_new = (u_ls + c).astype(np.float32)
    info["mean_abs_corr"] = float(np.abs(c[valid]).mean()) if valid.any() else 0.0
    info["frac_nodes_shifted"] = float(np.mean(np.abs(x[1:] - np.round(w_prior[1:])) > 0.5))
    if return_debug:
        info["_lab"] = lab; info["_x"] = x; info["_E"] = E; info["_nEg"] = len(Eg)
    return u_new, valid, np.ones((H, W), np.float32), info


def split_pieces(lab, n, umb, piece_len):
    """Cut every fragment into pieces of about `piece_len` pixels by polar-angle bins (fragments never
    cross the branch cut, so theta is continuous on each), and return continuation edges (offset 0,
    weight = number of touching pixel pairs) between pieces of the same fragment."""
    H, W = lab.shape
    yy, xx = np.nonzero(lab)
    L = lab[yy, xx]
    th = np.arctan2(yy - umb[0], xx - umb[1])
    r = np.hypot(yy - umb[0], xx - umb[1])
    rmed = np.zeros(n + 1); cnt = np.bincount(L, minlength=n + 1)
    rmed = np.bincount(L, weights=r, minlength=n + 1) / np.maximum(cnt, 1)
    dth = piece_len / np.maximum(rmed[L], 1.0)
    b = np.floor((th + np.pi) / dth).astype(np.int64)
    key = L.astype(np.int64) * 100000 + b
    uk, inv = np.unique(key, return_inverse=True)
    new = np.zeros_like(lab); new[yy, xx] = inv + 1
    frag_of = np.zeros(len(uk) + 1, np.int64); frag_of[inv + 1] = L
    E = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = new[0:H - dy, max(0, -dx):W - max(0, dx)]
        c = new[dy:H, max(0, dx):W - max(0, -dx)]
        m = (a > 0) & (c > 0) & (a != c)
        if m.any():
            pa, pc = a[m], c[m]
            ok = frag_of[pa] == frag_of[pc]
            E.append(np.stack([pa[ok], pc[ok], np.zeros(ok.sum()), np.ones(ok.sum())], 1))
    E = np.concatenate(E) if E else np.zeros((0, 4))
    nn = len(uk)
    E = _aggregate(E, nn, 0.5) if len(E) else E
    return new, nn, E


def slice_fibers(fib, z, dz, families=None):
    """Fibre samples within |z - z_slice| <= dz, as (yx, run id), keeping each run in order."""
    P, F, S = fib["points"], fib["fiber"], fib["segment"]
    m = np.abs(P[:, 0] - z) <= dz
    if families is not None:
        fam_of = dict(zip(fib["ids"].tolist(), fib["family"].tolist()))
        ok = np.array([fam_of.get(int(i), "") in families for i in fib["ids"]])
        good_ids = set(fib["ids"][ok].tolist())
        m &= np.isin(F, list(good_ids))
    idx = np.flatnonzero(m)
    # split runs where the fibre leaves the window (index jump)
    run = F[idx] * 1000 + S[idx]
    brk = np.concatenate([[0], np.cumsum(np.diff(idx) != 1)])
    rid = run * 100000 + brk
    return P[idx, 1:].astype(np.float64), rid


class CachedFeat:
    """The slice features the refinement needs (surface, nx, ny, valid, umbilicus), cached on disk."""
    def __init__(self, d):
        self.surface = d["surface"].astype(np.float32) / 255.0
        self.nx = d["nx"].astype(np.float32); self.ny = d["ny"].astype(np.float32)
        self.valid = d["valid"]; self.umb_yx = d["umb"]
        self.spacing_prior = d["spacing"].astype(np.float32) if "spacing" in d else None


def cached_features(band, z, p, cache_dir, device="cuda"):
    import os
    from winding_auto.field import slice_features
    fn = os.path.join(cache_dir, f"feat_{int(z)}.npz")
    if os.path.exists(fn):
        return CachedFeat(np.load(fn))
    f = slice_features(band, int(z), p, device=device)
    d = dict(surface=np.round(f.surface * 255).astype(np.uint8), nx=f.nx.astype(np.float16), ny=f.ny.astype(np.float16),
             valid=f.valid, umb=np.asarray(f.umb_yx), spacing=f.spacing_prior.astype(np.float16))
    os.makedirs(cache_dir, exist_ok=True)
    tmp = f"{fn}.{os.getpid()}.tmp.npz"
    np.savez(tmp, **d); os.replace(tmp, fn)
    return CachedFeat(d)


def solve_l1_mcf(n_nodes, edges, prior, prior_w, scale=20.0, max_iter=20000):
    """The same L1 problem as solve_l1, solved as its dual min-cost circulation (OR-tools network
    simplex; offsets are integer costs, weights integer capacities after `scale`), node potentials
    recovered by shortest paths in the optimal residual graph (vectorised Bellman-Ford).  Much faster
    than the LP for 3-D windows."""
    from ortools.graph.python import min_cost_flow
    a = edges[:, 0].astype(np.int64); b = edges[:, 1].astype(np.int64)
    o = np.round(edges[:, 2]).astype(np.int64); w = np.maximum(1, np.round(edges[:, 3] * scale)).astype(np.int64)
    N = n_nodes + 2; root = n_nodes + 1
    pr = np.round(prior[: n_nodes + 1]).astype(np.int64)
    nodes = np.arange(n_nodes + 1)
    pw = max(1, int(round(prior_w * scale)))
    # x_b - x_a ~ o  for data edges;  x_f - x_root ~ pr_f for prior edges (x_root = 0)
    A = np.concatenate([a, np.full(len(nodes), root)]); B = np.concatenate([b, nodes])
    O = np.concatenate([o, pr]); Wc = np.concatenate([w, np.full(len(nodes), pw)])
    # arcs: A->B (cap W, cost O) and B->A (cap W, cost -O)
    tail = np.concatenate([A, B]); head = np.concatenate([B, A]); cost = np.concatenate([O, -O]); cap = np.concatenate([Wc, Wc])
    smcf = min_cost_flow.SimpleMinCostFlow()
    arcs = smcf.add_arcs_with_capacity_and_unit_cost(tail, head, cap, cost)
    smcf.set_nodes_supplies(np.arange(N), np.zeros(N, np.int64))
    st = smcf.solve()
    if st != smcf.OPTIMAL:
        raise RuntimeError(f"min cost flow status {st}")
    f = smcf.flows(arcs)
    # residual graph
    fw = f < cap
    bw = f > 0
    ru = np.concatenate([tail[fw], head[bw]]); rv = np.concatenate([head[fw], tail[bw]]); rc = np.concatenate([cost[fw], -cost[bw]]).astype(np.float64)
    d = np.full(N, np.inf); d[root] = 0.0
    for it in range(max_iter):
        cand = d[ru] + rc
        nd = d.copy()
        np.minimum.at(nd, rv, cand)
        if np.array_equal(nd, d):
            break
        d = nd
    # potentials: with reduced costs c + d_u - d_v >= 0 on residual arcs, x = -d or d; pick the better
    def obj(x):
        return float(np.sum(w * np.abs(x[b] - x[a] - o)) + pw * np.sum(np.abs(x[nodes] - pr)))
    best = None
    for sgn in (1.0, -1.0):
        x = np.where(np.isfinite(d), sgn * d, np.nan)[: n_nodes + 1]
        x = np.where(np.isfinite(x), x, pr).astype(np.float64)
        v = obj(x)
        if best is None or v < best[0]:
            best = (v, x)
    return best[1]
