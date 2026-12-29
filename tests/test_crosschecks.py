import numpy as np
import pytest

from scripts.check_patches import conservative
from scripts.check_strip import accuracy
from spiral_refine.plane import bracket, cut


def example():
    z, x = np.mgrid[-15:16, 0:7].astype(float)
    return np.stack([x + 0.25 * z, x * 2, z + x * 0.2], axis=-1)


def test_one_physical_plane_intersection_per_column():
    surface = example()
    i, j = bracket(surface, 0)
    assert np.all(surface[i, :, 2] < -8) and np.all(surface[j - 1, :, 2] > 8)
    p, rows = cut(surface[i:j], 0)
    np.testing.assert_allclose(p[:, 2], 0, atol=1e-8)
    np.testing.assert_allclose(p[:, 0], np.arange(7) * 0.95)
    np.testing.assert_allclose(rows + i, 15 - 0.2 * np.arange(7))


def test_ambiguous_plane_fails_closed():
    surface = example()
    with pytest.raises(ValueError, match="bracketed"):
        cut(surface, 30)
    with pytest.raises(ValueError, match="interior"):
        bracket(surface, 14)
    surface[17, 3, 2] = -1
    with pytest.raises(ValueError, match="multiple"):
        cut(surface, 0)


def test_transfer_comparison_detects_masks_and_coordinates():
    a = example() + 20
    b = a.copy()
    b[0, 1] = -1
    pair = accuracy(a, b)
    assert pair["only_first"] == 1 and pair["only_second"] == 0
    assert not pair["exactly_equal"] and pair["max_distance_L0"] == 0
    b[8, 4, 1] += 0.02
    with pytest.raises(ValueError, match="disagreement"):
        accuracy(a, b)


def test_patch_switch_and_angle_wrap_are_distinct():
    before = (
        np.array([1, 1, 0, 0, 0], bool),
        np.array([6.2, 0.1, 3.1, 1, 1]),
        np.array([10, 12, 9, 5, -1]),
    )
    after = (
        np.array([1, 1, 1, 1, 1], bool),
        np.array([0.1, 6.2, 3.0, 1, 1]),
        np.array([11, 11, 10, 5, 8]),
    )
    r = conservative(before, after)
    assert r["changed_after_seam_alignment"] == 1
    assert r["target_defined_both"] == 4
    assert r["refined_hits_with_same_target"] == 3
    assert r["penalised_change_pp"] == pytest.approx(20)
