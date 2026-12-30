import zipfile

import numpy as np
import pytest

from spiral_refine.correction import Correction, Refined
from spiral_refine.fr20 import FR20, winding


def test_identity_and_save(tmp_path):
    velocity = np.zeros((5, 6, 7, 3), dtype=np.float32)
    path = tmp_path / "flow.npz"
    c = Correction.from_velocity(velocity, (-10, 11, 20), 16, "a" * 64)
    c.save(path)
    clone = tmp_path / "copy.npz"
    c.save(clone)
    assert path.read_bytes() == clone.read_bytes()
    with zipfile.ZipFile(path) as saved:
        assert saved.namelist() == ["metadata.npy", "coefficients.npy"]
        assert all(
            i.create_system == 3 and i.date_time == (1980, 1, 1, 0, 0, 0) for i in saved.infolist()
        )
    b = Correction.load(path)
    assert b.source_sha256 == c.source_sha256
    xyz = np.array([[-10.0, 11.0, 20.0], [100.0, 120.0, 140.0]], np.float32)
    np.testing.assert_array_equal(b.apply(xyz), xyz)
    assert b.apply(np.empty((0, 3))).shape == (0, 3)
    assert b.apply(xyz[0]).shape == (3,)


@pytest.mark.parametrize("h", [8.0, 12.0, 16.0, 24.0, 48.0])
def test_worst_coefficient_roundtrip_and_orientation(h):
    rng = np.random.default_rng(502)
    grid = rng.choice(np.array([-128, 127], np.int8), size=(10, 11, 13, 3))
    warp = Correction(grid, (0.0, 0.0, 0.0), h)
    points = rng.uniform(-1.5, 13.5, size=(600, 3)).astype("f") * h
    out = warp.apply(points)
    inv = warp.apply(out, inverse=True)
    assert np.max(np.abs(inv - points)) < 0.00025
    # A dense sign-alternating stress test, including the zero-extended boundary.
    axes = np.eye(3, dtype="f") * 0.1
    jac = (warp.apply(points[:, None] + axes) - warp.apply(points[:, None] - axes)) / 0.2
    assert np.min(np.linalg.det(jac)) > 0


def test_constant_field_and_inverse_sign():
    v = np.zeros((12, 10, 11, 3), np.int8)
    v[:] = [48, -32, 8]
    c = Correction(v, (0, 0, 0), 16)
    xyz = np.array([64, 64, 64])
    np.testing.assert_allclose(c.apply(xyz), [67, 62, 64.5], atol=1e-5)
    np.testing.assert_allclose(c.apply(xyz, inverse=True), [61, 66, 63.5], atol=1e-5)
    np.testing.assert_array_equal(c.apply(xyz + 2000), xyz + 2000)


def test_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        Correction(np.zeros((3, 3, 3, 3)), (0, 0, 0), 16)
    with pytest.raises(ValueError):
        Correction(np.zeros((3, 3, 3, 3), np.int8), (0, 0, 0), 0)
    warp = Correction(np.zeros((3, 3, 3, 3), np.int8), (0, 0, 0), 16, "0" * 64)
    with pytest.raises(ValueError):
        warp.apply([1.0, 0.0, np.nan])
    with pytest.raises(ValueError):
        warp.apply([0.0])

    class Stub:
        sha256 = "1" * 64

    with pytest.raises(ValueError):
        Refined(Stub(), warp)
    p = tmp_path / "wrong.bin"
    p.write_bytes(b"not an allowed checkpoint")
    with pytest.raises(ValueError, match="Unknown checkpoint"):
        FR20(p, p)


def test_winding_coordinates():
    xyz = [[12, 0, 30], [12, 40, 0], [0, 0, -50], [1, -20, 0]]
    k, a = winding(xyz, 10)
    np.testing.assert_allclose(a, [0, 0.25, 0.5, 0.75], atol=1e-6)
    np.testing.assert_allclose(k, [3, 3.75, 4.5, 1.25], atol=1e-6)


def test_prevent_using_a_crop_as_a_complete_field():
    from spiral_refine.fr20 import CHECKPOINTS

    field = Correction(np.zeros((5, 5, 5, 3), np.int8), (382, 638, 510), 8, CHECKPOINTS[1])
    with pytest.raises(ValueError, match="cropped"):
        field.require_full()
    # The portable demo and explicit spatial use on the crop still work.
    np.testing.assert_allclose(field.apply([390, 646, 518]), [390, 646, 518])
    unknown = Correction(field.coefficients, field.origin, 8)
    with pytest.raises(ValueError, match="digest"):
        unknown.require_full()
