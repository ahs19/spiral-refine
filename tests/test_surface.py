import json

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from spiral_refine.correction import Correction
from spiral_refine.ct import CT, _intersections, section_frame, surface_normals
from spiral_refine.fr20 import winding
from spiral_refine.surface import Window, move_surface, read_xyz, write_surface


def grid():
    z, x = np.mgrid[122:129, 311:320].astype(np.float32)
    return np.stack((x, np.full_like(x, 140), z), axis=-1)


def test_orientation_and_intercept():
    w = Window(10.999, 3150, 151, 7, 1.0)
    spiral = w.spiral(19.17)
    q, t = winding(spiral, 19.17)
    assert set(np.rint(q).astype(int).ravel()) == {10, 11}
    assert np.all(np.diff(q + t, axis=1) < 0)
    np.testing.assert_allclose(q, np.rint(q), atol=3.0e-6)
    np.testing.assert_array_equal(spiral[:, 0, 0], np.arange(3147, 3154))
    with pytest.raises(ValueError, match="axis"):
        Window(0.2, 3150, 51, 7).spiral(19.17)


@pytest.mark.parametrize("level", [0, 2])
def test_export_and_reapply(tmp_path, level):
    xyz = grid()
    valid = np.ones(xyz.shape[:2], bool)
    valid[-1, 0] = False
    src = tmp_path / "original"
    dest = tmp_path / "moved"
    orientation = {"z_direction_is_top_to_bottom": None}
    info = write_surface(src, xyz, 1.0, "test", level=level, valid=valid, orientation=orientation)
    assert info["valid_quads"] == 6 * 8 - 1
    assert info["opposing_triangle_normals"] == 0
    assert info["triangle_area_cm2"] == pytest.approx(info["nominal_cm2"])
    c = np.zeros((10, 10, 10, 3), np.int8)
    c[..., 0] = 16
    move_surface(src, dest, Correction(c, (280, 108, 90), 8), level=level)
    scale = 4 if level == 0 else 1
    raw = read_xyz(dest)
    np.testing.assert_allclose(raw[valid], (xyz[valid] - [1, 0, 0]) * scale, atol=3.0e-5)
    assert np.all(raw[~valid] == -1)
    meta = json.loads((dest / "meta.json").read_text())
    assert meta["grid_orientation"] == orientation
    assert meta["scale"] == [1 / scale] * 2
    assert meta["uuid"] != json.loads((src / "meta.json").read_text())["uuid"]
    assert meta["bbox"][1] == raw[valid].max(axis=0).tolist()
    with pytest.raises(FileExistsError):
        write_surface(dest, xyz, 1.0, "duplicate")


def test_section_plane_and_normals():
    xyz = grid()
    sec = section_frame(xyz, 9, 7)
    assert np.all(sec[..., 2] == 125)
    np.testing.assert_array_equal(sec[3, 4], xyz[3, 4])
    assert np.all(surface_normals(xyz)[..., 1] == -1)
    np.testing.assert_array_equal(np.diff(sec[..., 0], axis=1), 1.0)


def test_padded_intersections_and_trilinear(tmp_path):
    a = np.array([[[127.2, 128.7, 127.6], [128.9, 128.4, 128.1]]], np.float32)
    lo, hi, ids = _intersections(a, 2, 128)
    assert len(ids) == 8
    for i, j, k in ids:
        p = tmp_path / str(i) / str(j) / str(k)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bytes([10 * i + 4 * j + k]) * (128**3))
    reader = CT(tmp_path, offline=True)
    box = reader.box(a, 2)
    inp = box[0]
    assert inp.shape == tuple(hi - lo)
    np.testing.assert_allclose(reader.sample(box, a)[0, 0], 10 * 0.6 + 4 + 0.2, atol=1.0e-4)
    np.testing.assert_allclose(reader.sample(box, a)[0, 1], 15)
    np.testing.assert_allclose(
        reader.sample(box, a),
        map_coordinates(inp.astype(float), np.moveaxis(a[..., ::-1] - lo, -1, 0), order=1),
    )


def test_separate_mask_and_invalid_scale(tmp_path):
    import tifffile

    xyz = grid()
    src = tmp_path / "original"
    write_surface(src, xyz, 1.0, "test", level=2)
    c = Correction(np.zeros((3, 3, 3, 3), np.int8), (0, 0, 0), 8)
    m = np.ones(xyz.shape[:2], np.uint8)
    m[2, 5] = 0
    tifffile.imwrite(src / "mask.tif", m)
    dst = tmp_path / "out"
    info = move_surface(src, dst, c, level=2)
    assert info["valid_vertices"] == m.size - 1
    assert info["valid_quads"] == 6 * 8 - 4
    assert np.all(read_xyz(dst)[2, 5] == -1)
    tifffile.imwrite(src / "mask.tif", m[:-1])
    with pytest.raises(ValueError, match="mask.tif"):
        read_xyz(src)
    for scale in ([0, 0], [-1, -1], [1.0, 1.1], [None], "one"):
        (src / "meta.json").write_text(json.dumps({"scale": scale, "format": "tifxyz"}))
        with pytest.raises(ValueError, match="isotropic"):
            move_surface(src, tmp_path / "bad", c, level=2)


def test_prevent_wrong_seed_level_and_double_move(tmp_path):
    from spiral_refine.fr20 import CHECKPOINTS

    field = Correction(np.zeros((3, 3, 3, 3), np.int8), (0, 0, 0), 8, CHECKPOINTS[1])
    for i, (name, level, seed, error) in enumerate(
        [
            ("Reference PHerc0332 20251211183505 FR20 seed 2 L0", 0, None, "seed"),
            ("Reference PHerc0332 20251211183505 FR20 seed 1 L0", 0, 2, "seed"),
            ("Reference PHerc0332 20251211183505 FR20 seed 1 L0", 2, None, "level"),
            ("Reference PHerc0332 20251211183505 FR20 seed 1 L2", 0, None, "level"),
            ("Refined PHerc0332 20251211183505 FR20 seed 1 L0", 0, None, "already"),
            ("Reference PHerc0332 20251211183506 FR20 seed 1 L0", 0, None, "Expected"),
            ("Reference PHerc0100 FR20 seed 1 L0", 0, None, "Expected"),
            ("NTW", 0, 1, "Expected"),
            ("unknown", 0, None, "Unknown"),
        ]
    ):
        src = tmp_path / f"bad{i}"
        write_surface(src, grid(), 1.0, name, level=0)
        with pytest.raises(ValueError, match=error):
            move_surface(src, tmp_path / "out", field, level=level, seed=seed)
        assert not (tmp_path / "out").exists()
    write_surface(tmp_path / "unknown", grid(), 1, "unknown")
    move_surface(tmp_path / "unknown", tmp_path / "out", field, level=0, seed=1)
    with pytest.raises(ValueError, match="already"):
        move_surface(tmp_path / "out", tmp_path / "again", field, level=0, seed=1)
