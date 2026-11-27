"""Build the edge system for a set of slices and solve the dense winding field."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage as ndi

from .data import Band
from .features import (edge_weights, estimate_sense, orient_normals, polar_angle, wrap, wrapped_phase)
from .solve import EdgeData, solve_cascadic


@dataclass
class SliceFeatures:
    phi: np.ndarray
    rel: np.ndarray
    valid: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    theta: np.ndarray
    umb_yx: np.ndarray
    surface: np.ndarray
    inside: np.ndarray | None = None
    spacing_prior: np.ndarray | None = None
    grad_yx: tuple | None = None      # (gy, gx, weight) winding gradient targets (facing mode)


def slice_features(band: Band, z: int, p: dict, device: str = "cuda") -> SliceFeatures:
    """Wrapped winding phase and weights for one slice.

    phase_source: "surface" (ray-cast distances in the surface mask; default), "lasagna" (the cos
    channel) or "fused" (phasor average of both where both exist).
    """
    from .features import mask_phase, structure_tensor_normals
    source = p.get("phase_source", "surface")
    keys = ["surface"] + (["cos"] if source in ("lasagna", "fused") else []) + (["ct"] if source == "facing" else [])
    s = band.slice(z, keys=tuple(keys))
    umb = s["umbilicus_yx"]
    mask = s["surface"]
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    r = np.hypot(yy - umb[0], xx - umb[1])
    dens = ndi.gaussian_filter(mask, p.get("density_sigma", 8.0))
    # drop the false ring the volume mask leaves at the scan boundary: components of the mask that
    # are thicker than any sheet (distance to background larger than `max_sheet_thickness`)
    thr = float(p.get("max_sheet_thickness", 4.0))
    thick = ndi.distance_transform_edt(mask > 0.5) > thr
    if thick.any():
        # only the thick region itself (plus a margin) is removed; sheets that touch it keep all
        # but their last few voxels
        bad = ndi.binary_dilation(thick, iterations=int(np.ceil(thr)) + 2)
        mask = np.where(bad, 0.0, mask).astype(np.float32)
    inside = (dens > p.get("density_min", 0.03)) & (r > p.get("core_radius", 20.0))
    nx_st, ny_st, coh = structure_tensor_normals(mask, p.get("st_sigma_grad", 1.5), p.get("st_sigma_tensor", 10.0))
    nx_o, ny_o, _ = orient_normals(nx_st, ny_st, umb)
    normals = p.get("normals", "auto")   # auto: Lasagna where available, structure tensor elsewhere
    if source in ("lasagna", "fused") or normals in ("auto", "lasagna"):
        try:
            sl = band.slice(z, keys=("nx", "ny"))
            nx_l, ny_l, nmag = orient_normals(sl["nx"], sl["ny"], umb)
            has_l = nmag > 0.05
        except Exception:
            has_l = np.zeros(mask.shape, bool)
            nx_l, ny_l = nx_o, ny_o
        if normals in ("auto", "lasagna") or source == "lasagna":
            nx_o, ny_o = np.where(has_l, nx_l, nx_o), np.where(has_l, ny_l, ny_o)
            coh = np.where(has_l, np.maximum(coh, 0.8), coh)
    from .features import orient_normals_coherent
    nx_o, ny_o = orient_normals_coherent(nx_o, ny_o, umb, sigma=p.get("orient_sigma", 20.0), iters=p.get("orient_iters", 3), weight=coh)
    grad_yx = None
    if source == "facing":
        from .fragments import facing_gradient
        fgy, fgx, fw, fok, _, _ = facing_gradient(mask, s["ct"], nx_o, ny_o, umb, p, device=device)
        grad_yx = (fgy, fgx, fw * np.clip(coh, 0, 1))
    phi_m, d_lo, d_hi, hit = mask_phase(mask, nx_o, ny_o, p["max_spacing"], device=device)
    spacing_ok = (d_lo + d_hi >= p["min_spacing"]) & (d_lo + d_hi <= p["max_spacing"])
    rel_m = np.clip(coh, 0, 1) * hit * spacing_ok
    phi, rel, valid = phi_m, rel_m.astype(np.float32), inside & hit & spacing_ok
    if source in ("lasagna", "fused"):
        phi_l, rel_l = wrapped_phase(s["cos"], nx_o, ny_o, smooth=p.get("cos_smooth", 1.0))
        rel_l = rel_l * has_l
        if source == "lasagna":
            phi, rel, valid = phi_l, rel_l.astype(np.float32), inside & has_l
        else:  # phasor average weighted by reliability
            zc = rel_m * np.exp(1j * phi_m) + rel_l * np.exp(1j * phi_l)
            phi = np.angle(zc).astype(np.float32)
            rel = np.clip(np.abs(zc) / np.maximum(rel_m + rel_l, 1e-6), 0, 1).astype(np.float32) * np.maximum(rel_m, rel_l)
            valid = inside & (hit | has_l)
    theta = polar_angle(phi.shape, umb)
    # local spacing estimate for the prior: smoothed d_lo + d_hi where measured, global median elsewhere
    sp_meas = np.where(hit & spacing_ok, d_lo + d_hi, np.nan).astype(np.float32)
    med = float(np.nanmedian(sp_meas)) if np.isfinite(sp_meas).any() else 0.5 * (p["min_spacing"] + p["max_spacing"])
    num = ndi.gaussian_filter(np.nan_to_num(sp_meas, nan=0.0), p.get("spacing_sigma", 15.0))
    den = ndi.gaussian_filter(np.isfinite(sp_meas).astype(np.float32), p.get("spacing_sigma", 15.0))
    spacing_prior = np.where(den > 0.05, num / np.maximum(den, 1e-6), med).astype(np.float32)
    spacing_prior = np.clip(spacing_prior, p["min_spacing"], p["max_spacing"])
    if grad_yx is not None:
        valid = inside & (grad_yx[2] > 0)
    return SliceFeatures(phi, rel, valid, nx_o, ny_o, theta, umb, mask, inside, spacing_prior, grad_yx)


def _edges_for_sense(feats, band: Band, p: dict, sense: float, device: str) -> EdgeData:
    nz, H, W = len(feats), band.shape[1], band.shape[2]
    # allocate on the target device and fill slice by slice: host memory stays at one slice
    ty = torch.zeros((nz, H - 1, W), dtype=torch.float32, device=device)
    tx = torch.zeros((nz, H, W - 1), dtype=torch.float32, device=device)
    wy = torch.zeros_like(ty)
    wx = torch.zeros_like(tx)
    tz = torch.zeros((max(nz - 1, 0), H, W), dtype=torch.float32, device=device)
    wz = torch.zeros_like(tz)
    two_pi = 2 * np.pi
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
    prior_w = float(p.get("prior_weight", 0.02))
    for i, f in enumerate(feats):
        if f.grad_yx is not None:
            fgy, fgx, fw = f.grad_yx
            ey = np.minimum(fw[1:, :], fw[:-1, :])
            ex = np.minimum(fw[:, 1:], fw[:, :-1])
            gy = (0.5 * (fgy[1:, :] + fgy[:-1, :]) * 2 * np.pi).astype(np.float32)   # in phase units
            gx = (0.5 * (fgx[:, 1:] + fgx[:, :-1]) * 2 * np.pi).astype(np.float32)
        else:
            ey, ex, gy, gx = edge_weights(f.phi, f.rel, f.valid, f.nx, f.ny, p["min_spacing"], p["max_spacing"], p.get("residue_radius", 3))
        dthy = wrap(f.theta[1:, :] - f.theta[:-1, :])
        dthx = wrap(f.theta[:, 1:] - f.theta[:, :-1])
        # weak prior inside the papyrus region: one winding per local sheet spacing along the normal.
        # It only matters where the phase data are missing (holes, residues) and keeps the system
        # well posed there.
        sp = f.spacing_prior
        py_ = 0.5 * (f.ny[1:, :] + f.ny[:-1, :]) / (0.5 * (sp[1:, :] + sp[:-1, :]))
        px_ = 0.5 * (f.nx[:, 1:] + f.nx[:, :-1]) / (0.5 * (sp[:, 1:] + sp[:, :-1]))
        iny = (f.inside[1:, :] & f.inside[:-1, :]).astype(np.float32) * prior_w
        inx = (f.inside[:, 1:] & f.inside[:, :-1]).astype(np.float32) * prior_w
        # edges lying on a sheet (both ends in the mask) have a known phase difference of 0: they
        # pin w to be constant along each sheet, which stops the least-squares solution from drifting
        # slowly across sheets far from the inconsistencies that cause it
        sw = float(p.get("sheet_weight", 1.0))
        if sw != 1.0:
            on = f.surface > 0.5
            ey = ey * np.where(on[1:, :] & on[:-1, :], sw, 1.0)
            ex = ex * np.where(on[:, 1:] & on[:, :-1], sw, 1.0)
        gy_w = (gy - sense * dthy) / two_pi
        gx_w = (gx - sense * dthx) / two_pi
        ty[i] = T((ey * gy_w + iny * (py_ - sense * dthy / two_pi)) / np.maximum(ey + iny, 1e-12))
        tx[i] = T((ex * gx_w + inx * (px_ - sense * dthx / two_pi)) / np.maximum(ex + inx, 1e-12))
        wy[i] = T(ey + iny)
        wx[i] = T(ex + inx)
        if i > 0:
            g = feats[i - 1]
            dphi = wrap(f.phi - g.phi)
            dth = wrap(f.theta - g.theta)
            tz[i - 1] = T((dphi - sense * dth) / two_pi)
            wzi = (f.valid & g.valid).astype(np.float32) * np.minimum(f.rel, g.rel)
            wzi *= (np.abs(dphi) < p.get("z_max_jump", 2.0)).astype(np.float32)
            wz[i - 1] = T(wzi * p.get("z_weight", 0.5))
    return EdgeData(tz, ty, tx, wz, wy, wx)


def estimate_sense_by_residual(feats, band: Band, p: dict, device: str, log=print) -> float:
    """Solve the coarsest level of the pyramid for both senses; the wrong sense leaves a 1-winding
    inconsistency per turn that least squares cannot absorb, so its residual is larger."""
    from .solve import build_pyramid, pcg, weighted_residual
    res = {}
    for sense in (+1.0, -1.0):
        e = _edges_for_sense(feats, band, p, sense, device)
        pyr = build_pyramid(e, p.get("levels", 5))
        c = pyr[-1]
        u = torch.zeros(c.shape, dtype=c.ty.dtype, device=c.ty.device)
        u, _ = pcg(c, u, 1e-7 * float(c.wy.mean() + 1e-12), p.get("iters_coarse", 1500))
        res[sense] = weighted_residual(u, c)
        del e, pyr
    log(f"coarse residual per sense: +1 -> {res[1.0]:.4f}, -1 -> {res[-1.0]:.4f}")
    return 1.0 if res[1.0] <= res[-1.0] else -1.0


def build_edges(band: Band, zs: list[int], p: dict, sense: float | None = None, device="cuda", log=print):
    feats = [slice_features(band, z, p, device=device) for z in zs]
    if sense is None:
        sense = estimate_sense_by_residual(feats, band, p, device, log=log)
        log(f"outward sense (sign of dw/dtheta): {sense:+.0f}")
    e = _edges_for_sense(feats, band, p, sense, device)
    return e, feats, sense


class WindingField:
    """Dense field on the solved slices: w(z, y, x) = u + sense * theta / (2 pi), with a branch cut.

    Arrays are (nz, H, W) and may be numpy memmaps (the band does not have to fit in memory).
    """

    def __init__(self, zs, u, umb_yx, sense, valid, residual, spacing):
        self.zs = np.asarray(zs)
        self.u = u
        self.umb_yx = np.asarray(umb_yx, dtype=np.float64)   # (nz, 2) umbilicus per solved slice
        self.sense = float(sense)
        self.valid = valid
        self.residual = residual
        self.spacing = spacing
        self._theta_cache: dict[int, np.ndarray] = {}

    @property
    def shape(self):
        return self.u.shape

    def theta_slice(self, k: int) -> np.ndarray:
        if k not in self._theta_cache:
            if len(self._theta_cache) > 4:
                self._theta_cache.clear()
            self._theta_cache[k] = polar_angle(self.u.shape[1:], self.umb_yx[k])
        return self._theta_cache[k]

    def w_slice(self, k: int) -> np.ndarray:
        return np.asarray(self.u[k], dtype=np.float32) + self.sense * self.theta_slice(k) / (2 * np.pi)

    def w(self) -> np.ndarray:
        return np.stack([self.w_slice(k) for k in range(len(self.zs))])

    # -- interpolation at band-array coordinates (z mapped onto the solved slices) ----------------
    def _interp(self, arr, zyx: np.ndarray, order: int = 1) -> np.ndarray:
        zyx = np.asarray(zyx, dtype=np.float64)
        zi = np.interp(zyx[:, 0], self.zs, np.arange(len(self.zs)))
        out = np.zeros(len(zyx))
        k0 = np.clip(np.floor(zi).astype(int), 0, len(self.zs) - 1)
        k1 = np.clip(k0 + 1, 0, len(self.zs) - 1)
        f = np.clip(zi - k0, 0, 1)
        for k in np.unique(np.concatenate([k0, k1])):
            m0 = (k0 == k)
            m1 = (k1 == k)
            sl = np.asarray(arr[k], dtype=np.float32)
            if m0.any():
                out[m0] += (1 - f[m0]) * ndi.map_coordinates(sl, [zyx[m0, 1], zyx[m0, 2]], order=order, mode="nearest")
            if m1.any():
                out[m1] += f[m1] * ndi.map_coordinates(sl, [zyx[m1, 1], zyx[m1, 2]], order=order, mode="nearest")
        return out

    def _interp_theta(self, zyx: np.ndarray) -> np.ndarray:
        zyx = np.asarray(zyx, dtype=np.float64)
        zi = np.interp(zyx[:, 0], self.zs, np.arange(len(self.zs)))
        k = np.clip(np.rint(zi).astype(int), 0, len(self.zs) - 1)
        umb = self.umb_yx[k]
        return np.arctan2(zyx[:, 1] - umb[:, 0], zyx[:, 2] - umb[:, 1])

    def winding_difference(self, a_zyx: np.ndarray, b_zyx: np.ndarray) -> np.ndarray:
        """w(b) - w(a) along the short way round the umbilicus (no branch-cut ambiguity)."""
        ua = self._interp(self.u, a_zyx)
        ub = self._interp(self.u, b_zyx)
        tha = self._interp_theta(a_zyx)
        thb = self._interp_theta(b_zyx)
        return (ub - ua) + self.sense * wrap(thb - tha) / (2 * np.pi)

    def confidence_at(self, zyx: np.ndarray) -> np.ndarray:
        v = self._interp(self.valid, zyx, order=0)
        r = self._interp(self.residual, zyx)
        return v * np.exp(-r / 0.1)


def _solve_slice(feat, band: Band, p: dict, sense: float, device: str, log):
    """2-D least-squares integration of one slice with a robust refinement loop.

    After the first solve, (a) wherever the solved field decreases along the oriented normal over a
    neighbourhood, the local orientation was wrong, so the data targets there are negated (the phase
    of a flipped normal is minus the phase); (b) edges whose misfit exceeds `robust_delta` windings
    are down-weighted (Huber-like); then the system is re-solved from the previous solution.
    Returns (u, residual) as numpy float32.
    """
    e = _edges_for_sense([feat], band, p, sense, device)
    n_iter = int(p.get("robust_iters", 2))
    delta = float(p.get("robust_delta", 0.15))
    flip_sigma = float(p.get("flip_sigma", 6.0))
    two_pi = 2 * np.pi
    nx = torch.from_numpy(feat.nx).to(device)
    ny = torch.from_numpy(feat.ny).to(device)
    th = torch.from_numpy(feat.theta).to(device)
    dthy = torch.remainder(th[1:, :] - th[:-1, :] + np.pi, two_pi) - np.pi
    dthx = torch.remainder(th[:, 1:] - th[:, :-1] + np.pi, two_pi) - np.pi
    u = solve_cascadic(e, levels=p.get("levels", 5), iters_fine=p.get("iters_fine", 400), iters_coarse=p.get("iters_coarse", 1500), log=None)
    wy0, wx0 = e.wy.clone(), e.wx.clone()
    for it in range(n_iter):
        # (a) orientation check: outward gradient of the solved w along n, smoothed
        gy = torch.zeros_like(u[0]); gx = torch.zeros_like(u[0])
        dy = (u[0, 1:, :] - u[0, :-1, :]) + sense * dthy / two_pi
        dx = (u[0, :, 1:] - u[0, :, :-1]) + sense * dthx / two_pi
        gy[1:, :] += dy / 2; gy[:-1, :] += dy / 2
        gx[:, 1:] += dx / 2; gx[:, :-1] += dx / 2
        d = gy * ny + gx * nx
        d_s = torch.from_numpy(ndi.gaussian_filter(d.cpu().numpy(), flip_sigma)).to(device)
        flip = (d_s < -0.02).float() * (1.0 if p.get("flip", True) else 0.0)
        fy = torch.maximum(flip[1:, :], flip[:-1, :])
        fx = torch.maximum(flip[:, 1:], flip[:, :-1])
        if flip.sum() > 0:
            # data part of the target is (g - s dtheta)/2pi; flipping the orientation negates g only
            e.ty[0] = torch.where(fy > 0, -(e.ty[0] + sense * dthy / two_pi) - sense * dthy / two_pi, e.ty[0])
            e.tx[0] = torch.where(fx > 0, -(e.tx[0] + sense * dthx / two_pi) - sense * dthx / two_pi, e.tx[0])
            # mark as flipped so a second pass does not flip back
            flip_done = flip
        # (b) robust reweighting from the current misfit
        ry = torch.abs((u[0, 1:, :] - u[0, :-1, :]) - e.ty[0])
        rx = torch.abs((u[0, :, 1:] - u[0, :, :-1]) - e.tx[0])
        e.wy[0] = wy0[0] * torch.clamp(delta / ry.clamp_min(1e-6), max=1.0)
        e.wx[0] = wx0[0] * torch.clamp(delta / rx.clamp_min(1e-6), max=1.0)
        from .solve import pcg
        u, _ = pcg(e, u, 1e-7 * float(e.wy.mean() + 1e-12), p.get("iters_refine", 300))
        if log:
            log(f"    robust pass {it + 1}: flipped {int(flip.sum())} px, mean misfit {float((ry * (wy0[0] > 0)).sum() / (wy0[0] > 0).sum()):.4f}")
    ry = torch.abs((u[:, 1:, :] - u[:, :-1, :]) - e.ty) * (wy0 > 0)
    rx = torch.abs((u[:, :, 1:] - u[:, :, :-1]) - e.tx) * (wx0 > 0)
    res = torch.zeros_like(u)
    res[:, 1:, :] += ry
    res[:, :-1, :] += ry
    res[:, :, 1:] += rx
    res[:, :, :-1] += rx
    res = res / 4.0
    out = (u[0].cpu().numpy(), res[0].cpu().numpy())
    del e, u, ry, rx, res, wy0, wx0
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out


def _align_slices(field: WindingField, log) -> None:
    """Each 2-D solve fixes u only up to a constant; chain consecutive slices by the weighted median
    of their difference over jointly valid pixels (sheets are nearly vertical, so the true difference
    is small and smooth)."""
    offset = 0.0
    for k in range(1, len(field.zs)):
        a = np.asarray(field.u[k - 1], dtype=np.float32)
        b = np.asarray(field.u[k], dtype=np.float32)
        m = field.valid[k - 1] & field.valid[k]
        if m.sum() < 1000:
            d = 0.0
        else:
            d = float(np.median((b - a)[m][::7]))
        field.u[k] = b - d
    if hasattr(field.u, "flush"):
        field.u.flush()


def solve_field(band: Band, zs: list[int], p: dict, device="cuda", log=print, sense=None, store_dir=None) -> WindingField:
    """Solve every slice in zs (2-D, GPU), then align them along z.  Arrays are memmapped under
    store_dir when given (recommended for whole bands)."""
    import os
    nz, H, W = len(zs), band.shape[1], band.shape[2]
    if store_dir is not None:
        os.makedirs(store_dir, exist_ok=True)
        u = np.lib.format.open_memmap(os.path.join(store_dir, "u.npy"), mode="w+", dtype=np.float32, shape=(nz, H, W))
        residual = np.lib.format.open_memmap(os.path.join(store_dir, "residual.npy"), mode="w+", dtype=np.float16, shape=(nz, H, W))
        spacing = np.lib.format.open_memmap(os.path.join(store_dir, "spacing.npy"), mode="w+", dtype=np.float16, shape=(nz, H, W))
        valid = np.lib.format.open_memmap(os.path.join(store_dir, "valid.npy"), mode="w+", dtype=np.bool_, shape=(nz, H, W))
    else:
        u = np.zeros((nz, H, W), np.float32)
        residual = np.zeros((nz, H, W), np.float16)
        spacing = np.zeros((nz, H, W), np.float16)
        valid = np.zeros((nz, H, W), bool)
    umb = np.zeros((nz, 2))
    if sense is None:
        f0 = slice_features(band, zs[len(zs) // 2], p, device=device)
        sense = estimate_sense_by_residual([f0], band, p, device, log=log)
        log(f"outward sense (sign of dw/dtheta): {sense:+.0f}")
        del f0
    import time
    for k, z in enumerate(zs):
        t0 = time.time()
        f = slice_features(band, z, p, device=device)
        uk, rk = _solve_slice(f, band, p, sense, device, log)
        vk = f.valid
        rk = ndi.gaussian_filter(rk, 3.0)
        if p.get("fragment_refine", False):
            from .fragments import refine_slice
            uk, vk, ck = refine_slice(uk, f.surface, f.nx, f.ny, f.umb_yx, sense, f.valid, p, device=device, log=log)
            # confidence_at() maps residual r to exp(-r / 0.1); store the fragment confidence that way
            rk = -0.1 * np.log(np.clip(ck, 1e-3, 1.0))
        u[k] = uk
        residual[k] = rk.astype(np.float16)
        spacing[k] = np.clip(f.spacing_prior, 0, 1000).astype(np.float16)
        valid[k] = vk
        umb[k] = f.umb_yx
        if log and (k % 4 == 0 or k == nz - 1):
            log(f"slice {k + 1}/{nz} (z={z}) valid {f.valid.mean():.2f} mean residual {rk[f.valid].mean() if f.valid.any() else float('nan'):.4f} in {time.time() - t0:.1f}s")
        del f, uk, rk
    field = WindingField(np.array(zs), u, umb, sense, valid, residual, spacing)
    if nz > 1:
        _align_slices(field, log)
    return field
