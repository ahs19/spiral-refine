import numpy as np

from spiral_refine.audit import correction_checks, sensitivity
from spiral_refine.correction import Correction


class Reference:
    dr = 10.0

    def __init__(self, offset):
        self.offset = np.array(offset)

    def to_spiral(self, xyz):
        result = xyz.copy()
        result[:, 2] += self.dr * self.offset
        return result


def test_identity_checks():
    c = Correction(np.zeros((2, 2, 2, 3), np.int8), (0, 0, 0), 8)
    p = np.array([[5, 6, 7], [1, 2, 3]], np.float32)
    q = correction_checks(c, p)
    assert q["nonpositive_determinants"] == 0
    assert q["roundtrip_max_abs"] == 0.0
    assert q["determinant"]["0"] == q["determinant"]["1"] == 1.0


def test_joint_edge_masks():
    pts = np.tile([3100.0, 0.0, 50.0], (6, 1))
    info = sensitivity(
        Reference([0, 0, 0.7, 0, 0, 0]), Reference([0, 0, 0, 0, 0.6, 0]), [("xyz", pts)]
    )
    assert info["common_edges"] == 5
    assert info["jumps_on_common_edges"]["0.50"] == {
        "reference_only": 2,
        "refined_only": 2,
        "both": 0,
        "neither": 1,
    }
    assert info["largest_decrease"]["edge"] in (1, 2)
    assert info["largest_increase"]["edge"] in (3, 4)


def test_half_strength():
    from spiral_refine.strength import half_strength

    values = np.arange(-128, 128).astype(np.int8)
    arr = np.repeat(values, 3).reshape(4, 8, 8, 3)
    q = Correction(arr, (0, 0, 0), 8)
    h = half_strength(q)
    np.testing.assert_array_equal(h.coefficients, np.rint(arr * 0.5).astype(np.int8))
    assert not np.shares_memory(q.coefficients, h.coefficients)
