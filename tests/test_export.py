"""Export on a synthetic concentric-sheet field: relative chains count sheets outward, same-winding
chains stay on one sheet."""
import numpy as np

from winding_auto.export import relative_collections, same_winding_collections
from winding_auto.field import WindingField


class FakeBand:
    def __init__(self, H, W, umb, spacing):
        self.shape = (1, H, W)
        self.umb = np.array(umb, dtype=float)
        yy, xx = np.mgrid[0:H, 0:W]
        r = np.hypot(yy - self.umb[0], xx - self.umb[1])
        self.mask = (np.abs(((r / spacing) + 0.5) % 1.0 - 0.5) * spacing < 1.0).astype(np.float32)

    def umbilicus_yx(self, z):
        return self.umb

    def slice(self, z, keys=("surface",)):
        return {"surface": self.mask, "umbilicus_yx": self.umb}

    def work_to_fit(self, idx):
        return np.asarray(idx, dtype=float) * 2.0 + 0.5


def test_export_synthetic():
    H = W = 400
    spacing = 12.0
    band = FakeBand(H, W, (201.0, 199.0), spacing)
    yy, xx = np.mgrid[0:H, 0:W]
    r = np.hypot(yy - band.umb[0], xx - band.umb[1])
    theta = np.arctan2(yy - band.umb[0], xx - band.umb[1])
    sense = 1.0
    w = r / spacing                                   # concentric sheets at integer w
    u = (w - sense * theta / (2 * np.pi)).astype(np.float32)[None]
    valid = (r > 20) & (r < 180)
    field = WindingField(np.array([0]), u, np.array([band.umb]), sense, valid[None], np.zeros((1, H, W), np.float16), np.full((1, H, W), spacing, np.float16))
    p = {"min_spacing": 3.0, "max_spacing": 40.0, "core_radius": 20.0, "rays_per_slice": 12, "ray_tier_radii": [],
         "relative_slice_every": 1, "same_slice_every": 1, "min_confidence": 0.1, "same_point_spacing": 8.0}
    rng = np.random.default_rng(0)
    rel = relative_collections(band, field, p, rng)
    assert len(rel) >= 10
    for c in rel:
        q = (c.points_zyx - 0.5) / 2.0                 # back to work indices
        rr = np.hypot(q[:, 1] - band.umb[0], q[:, 2] - band.umb[1])
        assert np.all(np.diff(c.wind) == 1)
        assert np.allclose(np.diff(rr), spacing, atol=1.5)          # one sheet per step
        assert np.all(np.abs(rr / spacing - np.round(rr / spacing)) < 0.15)  # points sit on sheets
    same = same_winding_collections(band, field, p, rng)
    assert len(same) >= 5
    for c in same:
        q = (c.points_zyx - 0.5) / 2.0
        rr = np.hypot(q[:, 1] - band.umb[0], q[:, 2] - band.umb[1])
        assert np.ptp(rr) < 1.5                                     # stays on one sheet
