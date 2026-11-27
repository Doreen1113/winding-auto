"""Round trip of point collections in the VC3D / spiral-fitting JSON format."""
import json

import numpy as np

from winding_auto.pcl import Collection, filter_band, read_collections, write_collections


def test_round_trip(tmp_path):
    pts = np.array([[100.0, 20.0, 30.0], [101.0, 25.0, 31.0], [102.0, 30.0, 32.0]])  # z, y, x
    rel = Collection("rel", pts, wind=np.array([1.0, 2.0, 3.0]), confidence=0.7, point_confidence=np.array([0.9, 0.8, 0.7]))
    same = Collection("same", pts + 5, wind=None, confidence=0.5)
    path = tmp_path / "pcl.json"
    write_collections(path, [rel, same])
    doc = json.loads(path.read_text())
    assert doc["vc_pointcollections_json_version"] == "1"
    first = doc["collections"]["1"]["points"]["1"]
    assert first["p"] == [30.0, 20.0, 100.0]          # stored as x, y, z
    assert first["wind_a"] == 1.0 and first["confidence"] == 0.9
    assert doc["collections"]["2"]["points"]["4"]["wind_a"] is None
    back = read_collections(path)
    assert len(back) == 2
    assert np.allclose(back["1"].points_zyx, pts) and np.allclose(back["1"].wind, [1, 2, 3])
    assert back["2"].wind is None and back["2"].confidence == 0.5
    kept = filter_band(back, 101, 103, min_points=2)
    assert len(kept["1"].points_zyx) == 2 and "2" not in kept or len(kept.get("2", rel).points_zyx) >= 2
