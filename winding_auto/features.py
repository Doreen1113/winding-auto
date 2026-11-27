"""Per-voxel wrapped winding phase, oriented sheet normals and edge weights.

The Lasagna ``cos`` channel is ``0.5 + 0.5 cos(2 pi f)`` where ``f`` runs from 0 on one sheet to 1 on the
next sheet (``f = d_lo / spacing``).  So ``2 pi f`` is a *wrapped winding phase*; it is even in ``f``,
so the sign of ``sin`` is recovered from the gradient of the cosine field along the outward normal:
``d cos / d f = -pi sin(2 pi f)``, hence ``sign(sin) = -sign(grad(cos) . n_out)``.

Normals from Lasagna only carry a consistent sign along z (``nz >= 0``), which is meaningless for the
nearly vertical sheets of a scroll, so the in-plane sign is fixed by the direction away from the
umbilicus (``n . r_hat >= 0``); this is the same convention as the spiral fitter's winding axis.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def polar_angle(shape_yx: tuple[int, int], umb_yx: np.ndarray) -> np.ndarray:
    """theta(y, x) around the umbilicus for one slice, in (-pi, pi]."""
    yy, xx = np.mgrid[0:shape_yx[0], 0:shape_yx[1]].astype(np.float32)
    return np.arctan2(yy - umb_yx[0], xx - umb_yx[1]).astype(np.float32)


def radial_unit(shape_yx: tuple[int, int], umb_yx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:shape_yx[0], 0:shape_yx[1]].astype(np.float32)
    dy, dx = yy - umb_yx[0], xx - umb_yx[1]
    r = np.hypot(dy, dx) + 1e-6
    return dy / r, dx / r


def orient_normals(nx: np.ndarray, ny: np.ndarray, umb_yx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flip (nx, ny) of one slice so that they point away from the umbilicus; return (nx, ny, |n_inplane|)."""
    ry, rx = radial_unit(nx.shape, umb_yx)
    dot = nx * rx + ny * ry
    sgn = np.where(dot >= 0, 1.0, -1.0).astype(np.float32)
    mag = np.hypot(nx, ny).astype(np.float32)
    inv = np.where(mag > 1e-6, 1.0 / np.maximum(mag, 1e-6), 0.0)
    return (nx * sgn * inv).astype(np.float32), (ny * sgn * inv).astype(np.float32), mag


def wrapped_phase(cos01: np.ndarray, nx_o: np.ndarray, ny_o: np.ndarray, smooth: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Wrapped phase phi in (-pi, pi] of one slice and a sign-reliability map in [0, 1].

    cos01 is the decoded Lasagna cos channel in [0, 1]; nx_o, ny_o the oriented in-plane normal.
    """
    c = np.clip(2.0 * cos01.astype(np.float32) - 1.0, -1.0, 1.0)
    cs = ndi.gaussian_filter(c, smooth) if smooth > 0 else c
    gy = ndi.sobel(cs, axis=0) / 8.0
    gx = ndi.sobel(cs, axis=1) / 8.0
    proj = -(gy * ny_o + gx * nx_o)                      # ~ pi sin(phi) / spacing
    sin_mag = np.sqrt(np.clip(1.0 - c * c, 0.0, 1.0))
    sgn = np.where(proj >= 0, 1.0, -1.0).astype(np.float32)
    phi = np.arctan2(sgn * sin_mag, c).astype(np.float32)
    # reliability of the sign: |projected gradient| relative to the full gradient, scaled by |sin|
    gmag = np.hypot(gy, gx) + 1e-6
    rel = np.clip(np.abs(proj) / gmag, 0.0, 1.0)
    rel = np.where(sin_mag < 0.15, 1.0, rel)              # near a sheet the sign hardly matters
    return phi, rel.astype(np.float32)


def wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def phase_gradients(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Wrapped forward differences along y and x (Itoh); shapes (ny-1, nx) and (ny, nx-1)."""
    return wrap(phi[1:, :] - phi[:-1, :]), wrap(phi[:, 1:] - phi[:, :-1])


def residues(gy: np.ndarray, gx: np.ndarray) -> np.ndarray:
    """Phase residues on the dual grid (nonzero where the wrapped gradient is not integrable)."""
    loop = gx[:-1, :] + gy[:, 1:] - gx[1:, :] - gy[:, :-1]
    return np.round(loop / (2 * np.pi)).astype(np.int8)


def edge_weights(
    phi: np.ndarray,
    rel: np.ndarray,
    valid: np.ndarray,
    nx_o: np.ndarray,
    ny_o: np.ndarray,
    min_spacing: float,
    max_spacing: float,
    residue_radius: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Weights for the y- and x-edges of one slice plus the (unwrapped) gradient targets.

    An edge is trusted when both ends are valid, the sign recovery is reliable, the implied sheet
    spacing is physically plausible and it is not next to a phase residue.
    """
    gy, gx = phase_gradients(phi)
    # expected gradient from the normal: 2 pi / spacing along n.  Reject edges whose magnitude is
    # outside the plausible spacing window *in the normal direction*.
    gmax = 2 * np.pi / max(min_spacing, 1.0)
    gmin_full = 2 * np.pi / max_spacing
    def ok_pair(a: np.ndarray, axis: int) -> np.ndarray:
        if axis == 0:
            return a[1:, :] * a[:-1, :]
        return a[:, 1:] * a[:, :-1]
    def min_pair(a: np.ndarray, axis: int) -> np.ndarray:
        if axis == 0:
            return np.minimum(a[1:, :], a[:-1, :])
        return np.minimum(a[:, 1:], a[:, :-1])
    v = valid.astype(np.float32)
    wy = ok_pair(v, 0) * min_pair(rel, 0)
    wx = ok_pair(v, 1) * min_pair(rel, 1)
    # magnitude plausibility: |g| <= gmax always; and the gradient projected on n should not be
    # far below gmin (a sheet spacing larger than max_spacing is not papyrus)
    wy *= (np.abs(gy) <= gmax)
    wx *= (np.abs(gx) <= gmax)
    # residues
    res = residues(gy, gx) != 0
    if res.any():
        bad = ndi.binary_dilation(res, iterations=residue_radius)
        pad = np.zeros_like(valid, dtype=bool)
        pad[:-1, :-1] |= bad
        pad[1:, :-1] |= bad
        pad[:-1, 1:] |= bad
        pad[1:, 1:] |= bad
        keep = (~pad).astype(np.float32)
        wy *= min_pair(keep, 0)
        wx *= min_pair(keep, 1)
    # a soft penalty for edges whose local sheet frequency is implausibly low along the normal:
    # |n_y g_y + n_x g_x| estimates 2 pi / spacing; we only use it as an additional confidence
    return wy.astype(np.float32), wx.astype(np.float32), gy.astype(np.float32), gx.astype(np.float32)


def local_spacing(phi: np.ndarray, nx_o: np.ndarray, ny_o: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    """Sheet spacing in voxels from the phase gradient projected on the normal (smoothed)."""
    gy, gx = phase_gradients(phi)
    gyc = np.zeros_like(phi)
    gxc = np.zeros_like(phi)
    gyc[:-1] += gy / 2
    gyc[1:] += gy / 2
    gxc[:, :-1] += gx / 2
    gxc[:, 1:] += gx / 2
    k = gyc * ny_o + gxc * nx_o
    k = ndi.gaussian_filter(np.abs(k), sigma)
    return (2 * np.pi / np.maximum(k, 1e-3)).astype(np.float32)


def estimate_sense(phi: np.ndarray, valid: np.ndarray, umb_yx: np.ndarray, radii: np.ndarray) -> tuple[float, np.ndarray]:
    """Circulation of the wrapped phase gradient (in windings) around circles centred on the umbilicus.

    For a spiral the circulation is +1 or -1 per turn (the sign is the outward sense in the chosen
    theta orientation).  Returns (median circulation over circles that are fully valid, per-circle values).
    """
    vals = []
    H, W = phi.shape
    for r in radii:
        n = int(max(64, np.ceil(2 * np.pi * r)))
        t = np.linspace(-np.pi, np.pi, n, endpoint=False)
        yy = umb_yx[0] + r * np.sin(t)
        xx = umb_yx[1] + r * np.cos(t)
        if yy.min() < 1 or xx.min() < 1 or yy.max() > H - 2 or xx.max() > W - 2:
            continue
        ok = ndi.map_coordinates(valid.astype(np.float32), [yy, xx], order=0) > 0.5
        if ok.mean() < 0.98:
            continue
        p = ndi.map_coordinates(phi, [yy, xx], order=0)
        circ = np.sum(wrap(np.diff(np.append(p, p[0])))) / (2 * np.pi)
        vals.append(circ)
    vals = np.array(vals)
    return (float(np.median(vals)) if vals.size else float("nan")), vals


# ---------------------------------------------------------------------------------------------------
# Phase from the surface mask alone (no Lasagna needed)
# ---------------------------------------------------------------------------------------------------

def structure_tensor_normals(mask: np.ndarray, sigma_grad: float = 1.5, sigma_tensor: float = 4.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unsigned sheet normal (nx, ny) and coherence in [0, 1] from the structure tensor of the mask."""
    g = ndi.gaussian_filter(mask.astype(np.float32), sigma_grad)
    gy = ndi.sobel(g, axis=0)
    gx = ndi.sobel(g, axis=1)
    jyy = ndi.gaussian_filter(gy * gy, sigma_tensor)
    jxx = ndi.gaussian_filter(gx * gx, sigma_tensor)
    jxy = ndi.gaussian_filter(gx * gy, sigma_tensor)
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy)      # orientation of the principal eigenvector
    tr = jxx + jyy
    disc = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)
    coh = np.where(tr > 1e-9, disc / (tr + 1e-9), 0.0)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32), coh.astype(np.float32)


def mask_phase(mask: np.ndarray, nx_o: np.ndarray, ny_o: np.ndarray, max_spacing: float, device: str = "cuda",
               step: float = 0.5, threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Wrapped phase from ray-cast distances to the bracketing sheets along the oriented normal.

    Pixels on a sheet (mask > threshold) have phase 0.  For a pixel in the gap between two sheets,
    d_lo is the distance to the inner sheet along -n, d_hi the distance to the outer sheet along +n,
    and phi = 2 pi d_lo / (d_lo + d_hi) wrapped to (-pi, pi].  Rays that start on a sheet first
    leave it before a hit counts (this gives d_hi, the gap width, for on-sheet pixels).
    Returns (phi, d_lo, d_hi, hit); hit marks pixels with a sheet found in both directions.
    """
    import torch
    import torch.nn.functional as F

    H, W = mask.shape
    m = torch.from_numpy((mask > threshold).astype(np.float32)).to(device)[None, None]
    on_sheet = m[0, 0] > 0.5
    nx = torch.from_numpy(nx_o).to(device)
    ny = torch.from_numpy(ny_o).to(device)
    yy, xx = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32), torch.arange(W, device=device, dtype=torch.float32), indexing="ij")
    out = []
    for sgn in (-1.0, 1.0):
        dist = torch.full((H, W), float("inf"), device=device)
        left = ~on_sheet
        n_steps = int(max_spacing / step) + 1
        for i in range(1, n_steps):
            t = i * step
            sy = yy + sgn * t * ny
            sx = xx + sgn * t * nx
            grid = torch.stack([(sx / (W - 1)) * 2 - 1, (sy / (H - 1)) * 2 - 1], -1)[None]
            v = F.grid_sample(m, grid, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0] > 0.5
            hit = v & left & torch.isinf(dist)
            dist = torch.where(hit, torch.full_like(dist, t), dist)
            left = left | (~v)
        out.append(dist)
    d_lo, d_hi = out
    d_lo = torch.where(on_sheet, torch.zeros_like(d_lo), d_lo)
    hit = torch.isfinite(d_lo) & torch.isfinite(d_hi)
    frac = torch.where(hit, d_lo / (d_lo + d_hi).clamp_min(1e-6), torch.zeros_like(d_lo))
    phi = (2 * np.pi * frac + np.pi) % (2 * np.pi) - np.pi
    return (phi.cpu().numpy().astype(np.float32), d_lo.cpu().numpy(), d_hi.cpu().numpy(), hit.cpu().numpy())


def orient_normals_coherent(nx: np.ndarray, ny: np.ndarray, umb_yx: np.ndarray, sigma: float = 20.0, iters: int = 3,
                            weight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Give the unsigned normal field a spatially coherent outward sign.

    The radial rule (n . r_hat >= 0) is only reliable where the sheets are roughly concentric.  Where
    they run nearly radially (folds, compressed lobes) its sign flips with noise from pixel to pixel,
    which would make the phase gradient average to zero.  Starting from the radial rule, we repeatedly
    smooth the signed field, weighting pixels by how unambiguous their radial sign is, and re-sign
    every pixel to agree with its smoothed neighbourhood.
    """
    ry, rx = radial_unit(nx.shape, umb_yx)
    mag = np.hypot(nx, ny)
    inv = np.where(mag > 1e-6, 1.0 / np.maximum(mag, 1e-6), 0.0)
    ux, uy = nx * inv, ny * inv
    dot = ux * rx + uy * ry
    sgn = np.where(dot >= 0, 1.0, -1.0).astype(np.float32)
    conf = np.abs(dot).astype(np.float32)
    if weight is not None:
        conf = conf * weight
    for _ in range(iters):
        fx = ndi.gaussian_filter(sgn * ux * conf, sigma)
        fy = ndi.gaussian_filter(sgn * uy * conf, sigma)
        agree = ux * fx + uy * fy
        new = np.where(agree >= 0, 1.0, -1.0).astype(np.float32)
        # after the first pass the neighbourhood decides everywhere; keep a weak radial prior only
        # where the smoothed field itself is ambiguous
        amb = np.hypot(fx, fy) < 1e-3
        sgn = np.where(amb, sgn, new)
        conf = np.clip(np.abs(agree) / (np.hypot(fx, fy) + 1e-6), 0, 1).astype(np.float32)
    return (ux * sgn).astype(np.float32), (uy * sgn).astype(np.float32)
