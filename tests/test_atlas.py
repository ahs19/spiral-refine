import json

import numpy as np

from spiral_refine.atlas import Band, check_faces, export_atlas
from spiral_refine.surface import read_xyz, supported_quads


class Cylinder:
    dr = 19.2
    seed = 1

    def to_scan(self, points):
        return points[..., ::-1] + np.array([2000, 2000, 0])


class Volume:
    def valid(self, xyz, extra_inset=0):
        return xyz[..., 1] > 1000


def test_tile_overlap_and_level(tmp_path):
    band = Band(32.0, 31.9, 1900, 1996, 8, 11)
    out = tmp_path / "atlas"
    model = Cylinder()
    info = export_atlas(out, model, Volume(), band)
    z, t = band.coordinates(model.dr)
    assert len(info["tiles"]) >= 3
    assert info["opposing_triangle_normals"] == 0
    assert info["valid_quads"] == (len(z) - 1) * (len(t) - 1)
    a, b = info["tiles"][:2]
    x = read_xyz(out / a["directory"])
    y = read_xyz(out / b["directory"])
    np.testing.assert_array_equal(x[:, -1], y[:, 0])
    assert x[0, 0, 2] == 4 * 1900
    meta = json.loads((out / a["directory"] / "meta.json").read_text())
    assert meta["scale"] == [1 / 32, 1 / 32]


def test_remove_overstretched_and_folded_quads():
    y, x = np.mgrid[:9, :9]
    g = np.stack([x, y, x * 0], -1).astype("f4")
    g[4, 3] = [4.2, 4.2, 0]
    g[7, 6, 2] = 7
    good = check_faces(g, np.ones(x.shape, bool), 1)
    assert not good[4, 3]
    assert not good[7, 6]
    assert supported_quads(good)[0, 0]
