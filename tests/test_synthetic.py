"""End-to-end check on a synthetic Archimedean spiral: cos field + normals -> recovered winding field."""
import numpy as np
import torch

from winding_auto.features import edge_weights, estimate_sense, orient_normals, polar_angle, wrap, wrapped_phase
from winding_auto.solve import EdgeData, solve_cascadic


def synthetic(H=384, W=384, spacing=9.0, sense=+1.0, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    umb = np.array([H / 2 + 3.0, W / 2 - 5.0])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    r = np.hypot(yy - umb[0], xx - umb[1])
    th = np.arctan2(yy - umb[0], xx - umb[1])
    # w increases by one per sheet spacing radially; going once round (theta +2pi) adds `sense`
    w = r / spacing + sense * th / (2 * np.pi)
    cos01 = 0.5 + 0.5 * np.cos(2 * np.pi * w) + rng.normal(0, noise, (H, W))
    cos01 = np.clip(cos01, 0, 1).astype(np.float32)
    gy, gx = np.gradient(w)
    n = np.hypot(gy, gx) + 1e-9
    # normals with arbitrary sign (as Lasagna's in-plane sign is meaningless)
    sgn = np.where(rng.uniform(size=(H, W)) < 0.5, 1, -1)
    nx = (gx / n * sgn).astype(np.float32)
    ny = (gy / n * sgn).astype(np.float32)
    return w, cos01, nx, ny, umb, r


def run(sense_true, device="cpu"):
    w_true, cos01, nx, ny, umb, r = synthetic(sense=sense_true)
    nx_o, ny_o, _ = orient_normals(nx, ny, umb)
    phi, rel = wrapped_phase(cos01, nx_o, ny_o, smooth=1.0)
    valid = (r > 20) & (r < 170)
    s_est, _ = estimate_sense(phi, valid, umb, np.linspace(40, 150, 8))
    assert np.sign(s_est) == np.sign(sense_true) and abs(abs(s_est) - 1) < 0.15, s_est
    sense = 1.0 if s_est > 0 else -1.0
    wy, wx, gy, gx = edge_weights(phi, rel, valid, nx_o, ny_o, 3.0, 40.0)
    theta = polar_angle(phi.shape, umb)
    ty = (gy - sense * wrap(theta[1:] - theta[:-1])) / (2 * np.pi)
    tx = (gx - sense * wrap(theta[:, 1:] - theta[:, :-1])) / (2 * np.pi)
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None].to(device)
    e = EdgeData(T(np.zeros((0,) + phi.shape))[0:0] if False else torch.zeros((0,) + phi.shape, device=device), T(ty), T(tx),
                 torch.zeros((0,) + phi.shape, device=device), T(wy), T(wx))
    u = solve_cascadic(e, levels=4, iters_fine=300, iters_coarse=800, log=None)[0].cpu().numpy()
    w_rec = u + sense * theta / (2 * np.pi)
    # compare differences between random valid point pairs along short paths (avoid the branch cut)
    rng = np.random.default_rng(1)
    pts = np.argwhere(valid)
    a = pts[rng.choice(len(pts), 2000)]
    b = pts[rng.choice(len(pts), 2000)]
    d_true = w_true[a[:, 0], a[:, 1]] - w_true[b[:, 0], b[:, 1]]
    d_rec = (u[a[:, 0], a[:, 1]] - u[b[:, 0], b[:, 1]]) + sense * wrap(theta[a[:, 0], a[:, 1]] - theta[b[:, 0], b[:, 1]]) / (2 * np.pi)
    # the true difference is defined up to the branch: compare modulo the short-way convention
    d_true_short = (w_true[a[:, 0], a[:, 1]] - sense * theta[a[:, 0], a[:, 1]] / (2 * np.pi)) - (w_true[b[:, 0], b[:, 1]] - sense * theta[b[:, 0], b[:, 1]] / (2 * np.pi)) + sense * wrap(theta[a[:, 0], a[:, 1]] - theta[b[:, 0], b[:, 1]]) / (2 * np.pi)
    err = d_rec - d_true_short
    return float(np.mean(np.abs(err) < 0.25)), float(np.median(np.abs(err)))


def test_sense_positive():
    frac, med = run(+1.0)
    assert frac > 0.95 and med < 0.1, (frac, med)


def test_sense_negative():
    frac, med = run(-1.0)
    assert frac > 0.95 and med < 0.1, (frac, med)


if __name__ == "__main__":
    for s in (+1.0, -1.0):
        print("sense", s, "-> fraction within 0.25 winding, median abs err:", run(s))


def test_restrict_preserves_linear_slope():
    """A linear field has per-edge difference d at the fine level and 2d at the coarse level."""
    from winding_auto.solve import restrict
    H = W = 64
    d = 0.3
    ty = torch.full((1, H - 1, W), d)
    tx = torch.full((1, H, W - 1), 2 * d)
    e = EdgeData(torch.zeros((0, H, W)), ty, tx, torch.zeros((0, H, W)), torch.ones_like(ty), torch.ones_like(tx))
    c = restrict(e)
    assert torch.allclose(c.ty, torch.full_like(c.ty, 2 * d), atol=1e-5)
    assert torch.allclose(c.tx, torch.full_like(c.tx, 4 * d), atol=1e-5)
