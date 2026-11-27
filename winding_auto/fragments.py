"""Fragment-graph refinement of a slice's winding field.

Least-squares integration of a wrapped phase spreads every integer inconsistency (sheet ends,
contacts, folds) over the whole slice as slow drift, so a long traced sheet can pick up one or two
windings.  Here the integer structure is put into the optimisation itself:

1. the sheet mask is skeletonised and cut at junctions and at the theta branch cut; every remaining
   piece is a *fragment* on which the winding number w is constant by construction;
2. rays cast along the oriented normal from fragment pixels across the gaps give graph edges
   ``w_B - w_A = o`` with integer offsets ``o`` (count and sign from the local least-squares field,
   which is reliable over one gap, plus the branch-cut correction);
3. the fragment values are initialised by a maximum spanning tree (integer labels, the weakest links
   are the ones left out) and refined by iteratively reweighted L1 on the whole graph, so that the
   remaining inconsistencies end up as a few localised integer jumps instead of drift;
4. the dense field is rebuilt as ``u = (1 - f) u_lo + f u_hi`` from the two bracketing fragments, with
   ``f = d_lo / (d_lo + d_hi)`` the gap fraction.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy import ndimage as ndi
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, breadth_first_order


def fragment_labels(mask: np.ndarray, umb_yx: np.ndarray, min_len: int = 6) -> tuple[np.ndarray, int]:
    """Skeleton fragments (int32 labels, 0 = none) split at junctions and at the branch cut theta=pi."""
    from skimage.morphology import skeletonize

    sk = skeletonize(mask > 0.5)
    nb = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
    sk &= ~(sk & (nb >= 3))                       # drop junction pixels
    # branch cut: the half-line y = y_umb, x < x_umb; removing the row just above it disconnects
    # every 8-connected path that crosses it
    r0 = int(np.floor(umb_yx[0]))
    if 0 <= r0 < sk.shape[0]:
        sk[r0, : max(0, int(np.floor(umb_yx[1])))] = False
    lab, n = ndi.label(sk, structure=np.ones((3, 3), bool))
    if n == 0:
        return lab.astype(np.int32), 0
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_len
    keep[0] = False
    remap = np.zeros(n + 1, np.int32)
    remap[keep] = np.arange(1, keep.sum() + 1, dtype=np.int32)
    return remap[lab], int(keep.sum())


def cast_to_labels(lab: np.ndarray, nx: np.ndarray, ny: np.ndarray, max_dist: float, device: str = "cuda",
                   step: float = 0.5, origins: np.ndarray | None = None):
    """For every pixel (or the given (k, 2) origins) find the first fragment along -n and +n that is not
    the origin's own fragment.  Returns (lab_lo, d_lo, lab_hi, d_hi) with 0 / inf where nothing is hit."""
    import torch
    import torch.nn.functional as F

    H, W = lab.shape
    L = torch.from_numpy(lab.astype(np.float32)).to(device)[None, None]
    if origins is None:
        yy, xx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32), torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
        nxt = torch.from_numpy(nx).to(device)
        nyt = torch.from_numpy(ny).to(device)
        own = L[0, 0]
    else:
        yy = torch.from_numpy(origins[:, 0].astype(np.float32)).to(device)
        xx = torch.from_numpy(origins[:, 1].astype(np.float32)).to(device)
        oy, ox = origins[:, 0].astype(int), origins[:, 1].astype(int)
        nxt = torch.from_numpy(nx[oy, ox]).to(device)
        nyt = torch.from_numpy(ny[oy, ox]).to(device)
        own = torch.from_numpy(lab[oy, ox].astype(np.float32)).to(device)
    out = []
    for sgn in (-1.0, 1.0):
        hit_lab = torch.zeros_like(yy)
        hit_d = torch.full_like(yy, float("inf"))
        for i in range(1, int(max_dist / step) + 1):
            t = i * step
            sy = yy + sgn * t * nyt
            sx = xx + sgn * t * nxt
            grid = torch.stack([(sx / (W - 1)) * 2 - 1, (sy / (H - 1)) * 2 - 1], -1).reshape(1, -1, 1, 2)
            v = F.grid_sample(L, grid, mode="nearest", padding_mode="zeros", align_corners=True).reshape(yy.shape)
            new = (v > 0) & (v != own) & torch.isinf(hit_d)
            hit_lab = torch.where(new, v, hit_lab)
            hit_d = torch.where(new, torch.full_like(hit_d, t), hit_d)
        out += [hit_lab.round().long().cpu().numpy(), hit_d.cpu().numpy()]
    return out[0], out[1], out[2], out[3]


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def refine_slice(u_ls: np.ndarray, mask: np.ndarray, nx: np.ndarray, ny: np.ndarray, umb_yx: np.ndarray,
                 sense: float, valid: np.ndarray, p: dict, device: str = "cuda", log=None):
    """Return (u_refined, valid_refined, fragment_conf) for one slice.  u_ls is the least-squares
    solution (single-valued part); the output has the same convention w = u + sense theta / 2 pi."""
    H, W = mask.shape
    two_pi = 2 * np.pi
    min_sp, max_sp = float(p["min_spacing"]), float(p["max_spacing"])
    lab, n = fragment_labels(mask, umb_yx, int(p.get("fragment_min_len", 6)))
    if n < 2:
        return u_ls, valid, np.zeros((H, W), np.float32)
    yy, xx = np.nonzero(lab)
    theta_px = np.arctan2(yy - umb_yx[0], xx - umb_yx[1])
    stride = int(p.get("fragment_ray_stride", 2))
    sel = np.arange(0, len(yy), stride)
    orig = np.stack([yy[sel], xx[sel]], 1)
    lab_lo, d_lo, lab_hi, d_hi = cast_to_labels(lab, nx, ny, max_sp, device=device, origins=orig)
    A = lab[orig[:, 0], orig[:, 1]]
    th_a = theta_px[sel]
    ua = u_ls[orig[:, 0], orig[:, 1]]
    edges = []
    for B, d, sgn in ((lab_hi, d_hi, 1.0), (lab_lo, d_lo, -1.0)):
        ok = (B > 0) & np.isfinite(d) & (d >= min_sp) & (d <= max_sp)
        if not ok.any():
            continue
        hy = orig[ok, 0] + sgn * d[ok] * ny[orig[ok, 0], orig[ok, 1]]
        hx = orig[ok, 1] + sgn * d[ok] * nx[orig[ok, 0], orig[ok, 1]]
        hy = np.clip(hy, 0, H - 1); hx = np.clip(hx, 0, W - 1)
        th_b = np.arctan2(hy - umb_yx[0], hx - umb_yx[1])
        ub = ndi.map_coordinates(u_ls, [hy, hx], order=1, mode="nearest")
        dth_raw = th_b - th_a[ok]
        dw_ls = (ub - ua[ok]) + sense * _wrap(dth_raw) / two_pi           # continuous winding difference
        k = np.round(dw_ls)
        good = (k != 0) & (np.abs(dw_ls - k) < float(p.get("fragment_round_tol", 0.35)))
        cut = sense * (dth_raw - _wrap(dth_raw)) / two_pi                    # +-1 if the ray crosses the cut
        o = k + cut
        edges.append(np.stack([A[ok][good], B[ok][good], o[good]], 1))
    if not edges:
        return u_ls, valid, np.zeros((H, W), np.float32)
    E = np.concatenate(edges)
    a = E[:, 0].astype(np.int64); b = E[:, 1].astype(np.int64); o = E[:, 2]
    # aggregate parallel rays: per (min, max) node pair and offset value, count support
    swap = a > b
    a2 = np.where(swap, b, a); b2 = np.where(swap, a, b); o2 = np.where(swap, -o, o)
    key = (a2 * (n + 1) + b2) * 64 + (np.round(o2).astype(np.int64) + 32)
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    ea = (uk // 64) // (n + 1); eb = (uk // 64) % (n + 1); eo = (uk % 64 - 32).astype(np.float64)
    # conflicting offsets on the same pair: keep the majority
    pair = ea * (n + 1) + eb
    order = np.lexsort((-cnt, pair))
    first = np.ones(len(order), bool); first[1:] = pair[order][1:] != pair[order][:-1]
    pick = order[first]
    tot = np.bincount(np.searchsorted(np.unique(pair), pair), weights=cnt)
    share = cnt[pick] / tot[np.searchsorted(np.unique(pair), pair[pick])]
    ea, eb, eo, ew = ea[pick], eb[pick], eo[pick], cnt[pick] * share
    ew = ew * (share >= float(p.get("fragment_min_share", 0.6)))
    m = ew > 0
    ea, eb, eo, ew = ea[m], eb[m], eo[m], ew[m]
    nn = n + 1
    # LS prior per fragment: median of w_ls over the fragment (w = u + s theta / 2pi, theta with cut)
    w_px = u_ls[yy, xx] + sense * theta_px / two_pi
    order_px = np.argsort(lab[yy, xx], kind="stable")
    lab_sorted = lab[yy, xx][order_px]
    bounds = np.searchsorted(lab_sorted, np.arange(nn + 1))
    w_prior = np.zeros(nn)
    for f in range(1, nn):
        seg = w_px[order_px[bounds[f]:bounds[f + 1]]]
        if seg.size:
            w_prior[f] = np.median(seg)
    # 1) integer initialisation by a maximum spanning tree per connected component
    G = sp.coo_matrix((1.0 / (1.0 + ew), (ea, eb)), shape=(nn, nn)).tocsr()
    T = minimum_spanning_tree(G + G.T).tocoo()
    Tm = sp.coo_matrix((np.ones(len(T.row)), (T.row, T.col)), shape=(nn, nn)).tocsr()
    Tm = (Tm + Tm.T).tocsr()
    off = {}
    for i, j, oo in zip(ea, eb, eo):
        off[(int(i), int(j))] = oo
        off[(int(j), int(i))] = -oo
    ncomp, comp = connected_components(Tm, directed=False)
    w0 = w_prior.copy()
    for c in range(ncomp):
        nodes = np.flatnonzero(comp == c)
        nodes = nodes[nodes > 0]
        if len(nodes) < 2:
            continue
        root = nodes[np.argmax(np.bincount(lab[yy, xx], minlength=nn)[nodes])]
        seq, pred = breadth_first_order(Tm, root, directed=False, return_predecessors=True)
        val = {int(root): 0.0}
        for v_ in seq[1:]:
            val[int(v_)] = val[int(pred[v_])] + off[(int(pred[v_]), int(v_))]
        idx = np.array(list(val.keys())); vals = np.array(list(val.values()))
        # place the component at the LS level (integer shift relative to the prior)
        shift = np.median(w_prior[idx] - vals)
        w0[idx] = vals + shift
    # 2) robust L1 refinement on the whole graph (IRLS), prior pulls isolated parts to the LS level
    lam = float(p.get("fragment_prior_weight", 0.01))
    w = w0.copy()
    deg_w = None
    for it in range(int(p.get("fragment_irls_iters", 15))):
        r = w[eb] - w[ea] - eo
        rw = ew / np.maximum(np.abs(r), float(p.get("fragment_irls_eps", 0.05)))
        Lw = sp.coo_matrix((np.concatenate([-rw, -rw]), (np.concatenate([ea, eb]), np.concatenate([eb, ea]))), shape=(nn, nn)).tocsr()
        deg = -np.asarray(Lw.sum(axis=1)).ravel()
        Lw = Lw + sp.diags(deg + lam)
        rhs = np.zeros(nn)
        np.add.at(rhs, eb, rw * eo)
        np.add.at(rhs, ea, -rw * eo)
        rhs += lam * w_prior
        from scipy.sparse.linalg import cg
        w, _ = cg(Lw, rhs, x0=w, rtol=1e-8, maxiter=2000)
        deg_w = deg
    r = w[eb] - w[ea] - eo
    bad = np.abs(r) > 0.5
    # per-fragment confidence: support-weighted share of its edges that are satisfied
    sup = np.zeros(nn); ok_sup = np.zeros(nn)
    np.add.at(sup, ea, ew); np.add.at(sup, eb, ew)
    np.add.at(ok_sup, ea, ew * ~bad); np.add.at(ok_sup, eb, ew * ~bad)
    fconf = np.where(sup > 0, ok_sup / np.maximum(sup, 1e-9), 0.0) * (1 - np.exp(-sup / 4.0))
    if log:
        log(f"    fragments {n}, edges {len(ea)}, components {ncomp}, violated edges {bad.mean():.3f}")
    # 3) dense reconstruction
    lab_lo_px, dlo_px, lab_hi_px, dhi_px = cast_to_labels(lab, nx, ny, max_sp, device=device)
    yyg, xxg = np.mgrid[0:H, 0:W]
    theta = np.arctan2(yyg - umb_yx[0], xxg - umb_yx[1])
    def u_at_hit(L_, d_, sgn):
        hy = np.clip(yyg + sgn * np.where(np.isfinite(d_), d_, 0) * ny, 0, H - 1)
        hx = np.clip(xxg + sgn * np.where(np.isfinite(d_), d_, 0) * nx, 0, W - 1)
        th = np.arctan2(hy - umb_yx[0], hx - umb_yx[1])
        return w[L_] - sense * th / two_pi
    on = lab > 0
    u_out = u_ls.copy()
    u_on = w[lab] - sense * theta / two_pi
    u_lo = u_at_hit(lab_lo_px, dlo_px, -1.0); u_hi = u_at_hit(lab_hi_px, dhi_px, 1.0)
    both = (lab_lo_px > 0) & (lab_hi_px > 0) & np.isfinite(dlo_px) & np.isfinite(dhi_px) & ((dlo_px + dhi_px) <= max_sp)
    frac = np.where(both, dlo_px / np.maximum(dlo_px + dhi_px, 1e-6), 0.0)
    u_gap = (1 - frac) * u_lo + frac * u_hi
    # a gap between two fragments whose values differ by more than 1.5 windings is not trusted
    gap_ok = both & (np.abs((u_hi + sense * 0) - u_lo) < 1.5)
    u_out = np.where(gap_ok, u_gap, u_out)
    u_out = np.where(on, u_on, u_out)
    conf_px = np.where(on, fconf[lab], np.where(gap_ok, np.minimum(fconf[lab_lo_px], fconf[lab_hi_px]), 0.0))
    valid_out = valid & (on | gap_ok)
    return u_out.astype(np.float32), valid_out, conf_px.astype(np.float32)


def fragment_facing(lab: np.ndarray, n: int, ct: np.ndarray, nx: np.ndarray, ny: np.ndarray,
                    offsets=(2.0, 3.0)) -> tuple[np.ndarray, np.ndarray]:
    """Facing of every fragment relative to the (coherent, outward) normal field.

    The surface prediction marks the recto (inner) face of each sheet, so the papyrus body lies on the
    verso side: CT intensity is higher at +n than at -n for a sheet facing outward, and the other way
    round for a folded-back layer.  Returns (sigma, conf) per label (index 0 unused): sigma = +-1 and
    conf = |mean sign| * (1 - exp(-n_px / 20)).
    """
    yy, xx = np.nonzero(lab)
    L = lab[yy, xx]
    s = np.zeros(len(yy))
    for k in offsets:
        a = ndi.map_coordinates(ct, [yy + k * ny[yy, xx], xx + k * nx[yy, xx]], order=1, mode="nearest")
        b = ndi.map_coordinates(ct, [yy - k * ny[yy, xx], xx - k * nx[yy, xx]], order=1, mode="nearest")
        s += np.sign(a - b)
    s = np.sign(s)
    tot = np.bincount(L, weights=s, minlength=n + 1)
    cnt = np.bincount(L, minlength=n + 1).astype(float)
    mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)
    sigma = np.where(mean >= 0, 1.0, -1.0)
    conf = np.abs(mean) * (1 - np.exp(-cnt / 20.0))
    return sigma, conf


def facing_gradient(mask: np.ndarray, ct: np.ndarray, nx: np.ndarray, ny: np.ndarray, umb_yx: np.ndarray,
                    p: dict, device: str = "cuda"):
    """Winding-number gradient (gy, gx) in windings per pixel, a weight map and a validity map from
    sheet facings: crossing a gap from sheet A to sheet B along +n changes w by (sigma_A + sigma_B) / 2,
    i.e. +1 between two outward-facing sheets, 0 across a fold, -1 between two inward-facing ones."""
    lab, n = fragment_labels(mask, umb_yx, int(p.get("fragment_min_len", 6)))
    H, W = mask.shape
    if n < 2:
        z = np.zeros((H, W), np.float32)
        return z, z, z, np.zeros((H, W), bool), lab, None
    sigma, conf = fragment_facing(lab, n, ct, nx, ny, tuple(p.get("facing_offsets", (2.0, 3.0))))
    # hard prior: very short fragments or near-zero evidence count as outward-facing with low confidence
    min_conf = float(p.get("facing_min_conf", 0.2))
    sigma = np.where(conf >= min_conf, sigma, 1.0)
    conf = np.where(conf >= min_conf, conf, 0.1)
    lab_lo, d_lo, lab_hi, d_hi = cast_to_labels(lab, nx, ny, float(p["max_spacing"]), device=device)
    gap = d_lo + d_hi
    ok = (lab_lo > 0) & (lab_hi > 0) & np.isfinite(gap) & (gap >= float(p["min_spacing"])) & (gap <= float(p["max_spacing"]))
    dw = 0.5 * (sigma[lab_lo] + sigma[lab_hi])
    gmag = np.where(ok, dw / np.maximum(gap, 1e-6), 0.0)
    gy = (gmag * ny).astype(np.float32)
    gx = (gmag * nx).astype(np.float32)
    wgt = np.where(ok, np.minimum(conf[lab_lo], conf[lab_hi]), 0.0).astype(np.float32)
    return gy, gx, wgt, ok, lab, (sigma, conf)
