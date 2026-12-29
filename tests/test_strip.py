import numpy as np

from spiral_refine.cases import plane, residual
from spiral_refine.ct import surface_normals
from spiral_refine.strip import REGION, cross_section, locations, tiles


def test_finite_differences_across_all_seams():
    p = np.random.default_rng(21).normal(size=(287, 613, 3))
    count = np.zeros(p.shape[:2], int)
    actual = np.empty_like(p)
    for read, keep, write in tiles(*p.shape[:2]):
        count[write] += 1
        actual[write] = surface_normals(p[read])[keep]
    np.testing.assert_array_equal(count, 1)
    np.testing.assert_array_equal(actual, surface_normals(p))


def test_station_plane_and_turn_span():
    stations = locations()
    assert len(stations) == len(set(stations)) == 12
    assert stations[0] > 96 and stations[-1] < REGION.width - 97
    assert np.all(stations + stations[::-1] == REGION.width - 1)
    t = np.sqrt(
        REGION.turns**2 - np.array([-1, 1]) * (REGION.width - 1) / (2 * np.pi * 19.1756973)
    )
    assert 1 <= t[0] - t[1] < 1.001
    z, x = np.mgrid[0:3, 0:401].astype("f")
    array = np.stack([x, np.zeros_like(x), z], axis=-1)
    slab = cross_section(array, 200)
    np.testing.assert_array_equal(slab[144, 360], array[1, 200])
    np.testing.assert_array_equal(slab[..., 2], 1)


def test_jump_plane_is_xy_and_centred():
    p = np.array([[10 * i, 12 * i, 104.42] for i in range(10)], dtype=float)
    section, dots, unit = plane(p, 5)
    assert np.all(section[..., 2] == 104)
    np.testing.assert_allclose(dots.mean(0), 0, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(unit), 1)
    delta = (section[144, -1] - section[144, 0]) / 128
    np.testing.assert_allclose(delta[:2], unit, atol=1e-6)
    ideal = np.array([[0, 0, 10.0], [0, 0, 15.0], [0, 0, 11.0]])
    np.testing.assert_allclose(residual(ideal, 10), [-0.1, 0.4, 0.0])
