import numpy as np
import pytest

from spiral_refine import _native, portable


@pytest.mark.parametrize("spacing", [1, 8, 24, 48])
@pytest.mark.parametrize("inverse", [False, True])
def test_scipy_matches_native(spacing, inverse):
    rng = np.random.default_rng(37)
    origin = (301, 227, 115)
    points = np.asarray(origin) + rng.uniform(-2, 13, size=(220, 3)) * spacing
    points = points.astype("f")
    c = rng.integers(-128, 128, (10, 9, 11, 3), np.int8)
    a = portable.warp(points, c, origin, spacing, inverse)
    b = _native.warp(points, c, origin, spacing, inverse)
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=0)
    assert a.dtype == b.dtype


def test_invalid_coordinate():
    c = np.zeros((3, 3, 3, 3), np.int8)
    with pytest.raises(ValueError, match="invalid input"):
        portable.warp(np.array([[0.0, np.nan, 0.0]]), c, (0, 0, 0), 8, False)
