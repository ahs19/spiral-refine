import numpy as np
import pytest

from spiral_refine.correction import Correction
from spiral_refine.demo import crop


@pytest.mark.parametrize("spacing", [1, 3, 8, 12])
def test_cropped_flow(spacing):
    rand = np.random.default_rng(3010)
    a = rand.integers(-128, 128, size=(47, 54, 33, 3), dtype=np.int8)
    c = Correction(a, (480, 700, 1200), spacing, "b" * 64)
    points = np.array(c.origin) + rand.uniform([12, 19, 10], [19, 30, 16], (28, 3)) * spacing
    local = crop(c, points)
    assert local.coefficients.nbytes < c.coefficients.nbytes
    assert local.source_sha256 == c.source_sha256
    for inverse in [False, True]:
        np.testing.assert_allclose(
            local.apply(points, inverse=inverse),
            c.apply(points, inverse=inverse),
            atol=1e-5,
            rtol=0,
        )


def test_crop_edges():
    a = np.full((25, 27, 30, 3), -128, np.int8)
    c = Correction(a, (10, 11, 12), 1)
    xyz = np.array([[15, 16, 17], [17, 20, 14]], dtype=np.float32)
    np.testing.assert_array_equal(crop(c, xyz).apply(xyz), c.apply(xyz))
    with pytest.raises(ValueError, match="Outside"):
        crop(c, xyz + 100)
