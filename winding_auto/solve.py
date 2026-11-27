"""Global least-squares integration of the wrapped winding-phase gradient on a (z, y, x) grid.

We solve for a single-valued field ``u`` with ``w = u + s * theta / (2 pi)``, where ``theta`` is the
polar angle around the umbilicus and ``s`` is the outward sense (+1 / -1).  The data term asks the
finite differences of ``u`` to match the measured wrapped phase gradient (divided by 2 pi) minus the
``theta`` term, weighted per edge.  This is a weighted graph Laplacian system solved with
preconditioned conjugate gradients on the GPU, initialised coarse-to-fine.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class EdgeData:
    """Targets and weights for edges along z, y, x of a (nz, ny, nx) grid."""

    tz: torch.Tensor  # (nz-1, ny, nx)
    ty: torch.Tensor  # (nz, ny-1, nx)
    tx: torch.Tensor  # (nz, ny, nx-1)
    wz: torch.Tensor
    wy: torch.Tensor
    wx: torch.Tensor

    @property
    def shape(self):
        return (self.ty.shape[0], self.tx.shape[1], self.ty.shape[2])


def _apply_A(u: torch.Tensor, e: EdgeData, reg: float) -> torch.Tensor:
    out = reg * u
    d = (u[1:] - u[:-1]) * e.wz
    out[1:] += d
    out[:-1] -= d
    d = (u[:, 1:] - u[:, :-1]) * e.wy
    out[:, 1:] += d
    out[:, :-1] -= d
    d = (u[:, :, 1:] - u[:, :, :-1]) * e.wx
    out[:, :, 1:] += d
    out[:, :, :-1] -= d
    return out


def _rhs(e: EdgeData) -> torch.Tensor:
    b = torch.zeros(e.shape, dtype=e.ty.dtype, device=e.ty.device)
    d = e.tz * e.wz
    b[1:] += d
    b[:-1] -= d
    d = e.ty * e.wy
    b[:, 1:] += d
    b[:, :-1] -= d
    d = e.tx * e.wx
    b[:, :, 1:] += d
    b[:, :, :-1] -= d
    return b


def _diag(e: EdgeData, reg: float) -> torch.Tensor:
    d = torch.full(e.shape, reg, dtype=e.ty.dtype, device=e.ty.device)
    d[1:] += e.wz
    d[:-1] += e.wz
    d[:, 1:] += e.wy
    d[:, :-1] += e.wy
    d[:, :, 1:] += e.wx
    d[:, :, :-1] += e.wx
    return d


def pcg(e: EdgeData, u0: torch.Tensor, reg: float, iters: int, tol: float = 1e-6, log=None) -> tuple[torch.Tensor, float]:
    b = _rhs(e)
    u = u0.clone()
    r = b - _apply_A(u, e, reg)
    Minv = 1.0 / _diag(e, reg).clamp_min(1e-12)
    z = Minv * r
    p = z.clone()
    rz = torch.sum(r * z)
    b_norm = torch.sqrt(torch.sum(b * b)).item() + 1e-30
    res = math.sqrt(torch.sum(r * r).item()) / b_norm
    for it in range(iters):
        Ap = _apply_A(p, e, reg)
        alpha = rz / torch.sum(p * Ap).clamp_min(1e-30)
        u += alpha * p
        r -= alpha * Ap
        if it % 25 == 0:
            res = math.sqrt(torch.sum(r * r).item()) / b_norm
            if log is not None:
                log(f"  pcg it {it:5d} rel.res {res:.3e}")
            if res < tol:
                break
        z = Minv * r
        rz_new = torch.sum(r * z)
        p = z + (rz_new / rz.clamp_min(1e-30)) * p
        rz = rz_new
    return u, res


def restrict(e: EdgeData) -> EdgeData:
    """Coarsen in-plane by 2 (z unchanged).  Edge targets are summed along the edge direction and
    averaged across it; weights use the harmonic-type minimum along and mean across."""
    def pool2(a, dims):
        # average-pool over the given spatial dims with kernel 2 (dims subset of (1,2))
        k = [1, 1, 1]
        for d in dims:
            k[d] = 2
        return F.avg_pool3d(a[None, None], kernel_size=k, stride=k, ceil_mode=False)[0, 0]
    nz, ny, nx = e.shape
    ny2, nx2 = ny // 2, nx // 2
    # x-edges: fine edges (y, x)->(y, x+1); coarse edge between cells X and X+1 spans fine edges
    # (2X+1 -> 2X+2); but a consistent "sum along the path" uses the two fine edges 2X+1 and 2X+2.
    # We approximate with: target = 2 * mean of fine edge targets that lie between the two coarse
    # cell centres, i.e. edges at x = 2X+1 (the one crossing the coarse boundary) plus half of the
    # neighbours.  Simpler and exact for linear fields: coarse diff = sum of fine targets 2X+1 and
    # half of 2X and half of 2X+2.
    def along(t, w, axis):
        # t, w shape (..., n-1) along `axis`; produce coarse along that axis
        t = t.movedim(axis, -1)
        w = w.movedim(axis, -1)
        n = t.shape[-1] + 1
        m = n // 2
        tc = torch.zeros(t.shape[:-1] + (m - 1,), dtype=t.dtype, device=t.device)
        wc = torch.zeros_like(tc)
        wt = w * t
        # fine edges with index i connect cell i and i+1; coarse edge X connects coarse X and X+1,
        # fine path 2X -> 2X+2 covering fine edges 2X and 2X+1 plus 2X+2 for the half-steps
        i0 = torch.arange(0, m - 1, device=t.device) * 2
        for k, f in ((0, 0.5), (1, 1.0), (2, 0.5)):
            idx = (i0 + k).clamp(max=n - 2)
            tc += f * wt[..., idx]
            wc += f * w[..., idx]
        tc = 2.0 * tc / wc.clamp_min(1e-12)  # two fine edges per coarse edge: sum, not mean
        # coarse weight: average fine weight along the path (zero-weight fine edges count as missing)
        wavg = wc / 2.0
        return tc.movedim(-1, axis), wavg.movedim(-1, axis)
    # x direction: first coarsen along x then average across y
    tx_c, wx_c = along(e.tx, e.wx, 2)
    tx_c = pool2(tx_c * wx_c, (1,)) / pool2(wx_c, (1,)).clamp_min(1e-12)
    wx_c = pool2(wx_c, (1,))
    ty_c, wy_c = along(e.ty, e.wy, 1)
    ty_c = pool2(ty_c * wy_c, (2,)) / pool2(wy_c, (2,)).clamp_min(1e-12)
    wy_c = pool2(wy_c, (2,))
    if e.tz.shape[0] > 0:
        tz_c = pool2(e.tz * e.wz, (1, 2)) / pool2(e.wz, (1, 2)).clamp_min(1e-12)
        wz_c = pool2(e.wz, (1, 2))
    else:
        tz_c = torch.zeros((0, ny2, nx2), dtype=e.ty.dtype, device=e.ty.device)
        wz_c = torch.zeros_like(tz_c)
    # trim to consistent shapes
    tx_c, wx_c = tx_c[:, :ny2, :nx2 - 1], wx_c[:, :ny2, :nx2 - 1]
    ty_c, wy_c = ty_c[:, :ny2 - 1, :nx2], wy_c[:, :ny2 - 1, :nx2]
    tz_c, wz_c = tz_c[:, :ny2, :nx2], wz_c[:, :ny2, :nx2]
    return EdgeData(tz_c, ty_c, tx_c, wz_c, wy_c, wx_c)


def prolong(u: torch.Tensor, shape) -> torch.Tensor:
    up = F.interpolate(u[None, None], size=(u.shape[0], shape[1], shape[2]), mode="trilinear", align_corners=False)[0, 0]
    return up


def build_pyramid(e: EdgeData, levels: int) -> list[EdgeData]:
    pyramid = [e]
    for _ in range(levels - 1):
        if min(pyramid[-1].shape[1:]) < 64:
            break
        pyramid.append(restrict(pyramid[-1]))
    return pyramid


def weighted_residual(u: torch.Tensor, e: EdgeData) -> float:
    """Mean weighted absolute misfit of u against the edge targets (windings per edge)."""
    num = (torch.abs((u[:, 1:, :] - u[:, :-1, :]) - e.ty) * e.wy).sum() + (torch.abs((u[:, :, 1:] - u[:, :, :-1]) - e.tx) * e.wx).sum()
    den = e.wy.sum() + e.wx.sum()
    if e.tz.shape[0] > 0:
        num = num + (torch.abs((u[1:] - u[:-1]) - e.tz) * e.wz).sum()
        den = den + e.wz.sum()
    return float(num / den.clamp_min(1e-12))


def solve_cascadic(e: EdgeData, levels: int = 4, iters_fine: int = 400, iters_coarse: int = 1500, reg: float = 1e-7, log=print, pyramid=None) -> torch.Tensor:
    if pyramid is None:
        pyramid = build_pyramid(e, levels)
    u = torch.zeros(pyramid[-1].shape, dtype=e.ty.dtype, device=e.ty.device)
    for li in range(len(pyramid) - 1, -1, -1):
        lvl = pyramid[li]
        if u.shape != lvl.shape:
            u = prolong(u, lvl.shape)
        mean_w = float(torch.mean(lvl.wy)) + 1e-12
        it = iters_coarse if li > 0 else iters_fine
        if log:
            log(f"level {li} shape {tuple(lvl.shape)} iters {it}")
        u, res = pcg(lvl, u, reg * mean_w, it, log=log if li == 0 else None)
        if log:
            log(f"level {li} done rel.res {res:.3e}")
        u -= u.mean()
    return u
