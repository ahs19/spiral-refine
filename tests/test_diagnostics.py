import numpy as np
import pytest

from scripts.physical import paired
from scripts.trace_checks import compare_pair, phases, sustained


class Cylindrical:
    dr = 10

    def __init__(self, bias):
        self.bias = bias

    def to_spiral(self, p):
        sp = p[:, ::-1].copy()
        r = np.linalg.norm(sp[:, 1:], axis=1)
        sp[:, 1:] *= (1 + self.bias / r)[:, None]
        return sp

    def to_scan(self, q):
        sp = q.copy()
        r = np.linalg.norm(sp[:, 1:], axis=1)
        sp[:, 1:] *= (1 - self.bias / r)[:, None]
        return sp[:, ::-1]


def test_fixed_label_across_angle_cut():
    t = np.linspace(4.75, 6.75, 101)
    xyz = np.stack(
        [10 * t * np.cos(2 * np.pi * t), 10 * t * np.sin(2 * np.pi * t), np.zeros_like(t)], axis=1
    )
    info, pair = paired(Cylindrical(2), Cylindrical(0), xyz)
    assert info["fixed_label"] == info["corrected_own_label"] == 4
    np.testing.assert_allclose(pair[0, 0], 2, atol=1e-8)
    np.testing.assert_allclose(pair[1], 0, atol=1e-8)
    _, changed = paired(Cylindrical(0), Cylindrical(10), xyz)
    np.testing.assert_allclose(changed[1, 0], 10, atol=1e-8)


def test_runs_split_signs_and_include_large_errors():
    v = np.array([0.5, 0.6, 0.8, 0.9, -0.9, -0.8, -0.6, -0.5, 0, 4, 4, 4, 4])
    assert sustained(v, 0.5) == {"4": 12, "8": 0, "16": 0}
    assert sustained(v, 1.0)["4"] == 4


def test_same_edges_do_not_bridge_a_gap():
    v = np.array([0, 0.6, 0, 4, 0.2])
    w = np.array([0, 0.1, 0.6, 0.7, 0])
    a = phases([compare_pair(v, w)])[0]
    assert a["removed"] == 2
    assert a["introduced"] == 0
    assert a["common_edges"] == 2
    assert a["base_scored"] == 4
    assert a["new_scored"] == 5
    assert a["unconditional_pp"] == pytest.approx(0.0)


def test_absolute_winding_cannot_hide_a_one_turn_shift():
    from scripts.absolute import project

    turn = np.array([4.95, 5.05, 5.15, 5.25])
    theta = turn * 2 * np.pi
    xyz = np.stack(
        [10 * turn * np.cos(theta), 10 * turn * np.sin(theta), np.zeros_like(turn)], axis=-1
    )
    reference, r = project(Cylindrical(0), xyz, turn)
    _, b = project(Cylindrical(10), xyz, turn, reference)
    assert r["hit"].all() and not r["off"].any()
    assert b["off"].all() and not b["hit"].any()
    np.testing.assert_allclose(b["d"], 10, atol=1e-6)
    assert b["agreed"].all()
