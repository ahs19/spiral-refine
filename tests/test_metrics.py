import numpy as np

from spiral_refine.metrics import (
    aggregate_lines,
    line_counts,
    patch_targets,
    quad_centres,
    score_fibres,
)


class KnownSpiral:
    dr = 10.0

    def to_spiral(self, p):
        t = p[:, 0]
        a = 2.0 * np.pi * t
        r = self.dr * (t + p[:, 1])
        return np.column_stack((p[:, 2], r * np.sin(a), r * np.cos(a))).astype("f")


def test_frozen_denominators_and_no_jump_over_a_gap():
    xyz = np.array(
        [
            [0.90, 2, 1800],
            [1.1, 2, 1800],
            [1.3, 6, 1800],
            [1.4, 3, 1800],
            [1.5, 2, 1800],
            [1.6, 2, 1800],
            [1.7, 2, 99],
        ]
    )
    r = line_counts(KnownSpiral(), xyz)
    assert r == {"points": 7, "scored": 5, "n025": 4, "n05": 4, "jumps": 1}
    pooled = aggregate_lines([r, r])
    assert pooled["f025_cens"] == 4 / 7 and pooled["f025"] == 0.8
    assert pooled["jumps_per_1k"] == 200


def test_fibre_rates_are_separate():
    rows = [
        {"p": [0.15, 10, 1700], "w_cont": 10.15, "source_fiber": "a"},
        {"p": [0.35, 10, 1600], "w_cont": 10.35, "source_fiber": "a"},
        {"p": [0.15, 10, 1950], "w_cont": 10.62, "source_fiber": "b"},
    ]
    scores = score_fibres(KnownSpiral(), rows)
    assert scores["off"] == 1
    assert scores["equal_fibre_off"] == 0.5
    assert scores["pooled_off"] == 1 / 3
    assert scores["rejected"] == 1


def test_patch_erosion_and_coordinates():
    y, x = np.indices((6, 7))
    a = np.stack([x, y, np.full_like(x, 3073)], 2).astype("f")
    mask, p = quad_centres(a)
    assert p.shape == (3 * 4, 3)
    assert not mask[0].any() and not mask[:, -1].any()
    np.testing.assert_allclose(p[[0, -1]], [[1.5, 1.5, 3073], [4.5, 3.5, 3073]])


def test_unwrap_both_directions_and_disconnected_rows():
    mask = np.zeros((5, 4), bool)
    mask[[0, 2, 3, 4]] = True
    t = np.tile([0.91, 0.94, 0.04, 0.09], 4) * 2 * np.pi
    dr = np.float32(18.0)
    s = dr * np.tile([3.02, 3.03, 4.08, 4.07], 4).astype("f")
    target = patch_targets(mask, t.astype("f"), s, dr)
    assert np.isnan(target[:4]).all()
    np.testing.assert_allclose(target[4:], np.tile([3, 3, 4, 4], 3) * dr)
    target = patch_targets(mask, t[::-1].astype("f"), s[::-1], dr)
    np.testing.assert_allclose(target[4:], np.tile([4, 4, 3, 3], 3) * dr)
