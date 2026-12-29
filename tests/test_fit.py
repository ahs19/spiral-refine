from dataclasses import replace

import numpy as np
import pytest

from spiral_refine import _native
from spiral_refine.fit import Settings, observations, solve_slab, velocity, windows
from spiral_refine.tracks import lift


def fields():
    channel = np.zeros((1, 32, 32, 32), np.uint8)
    lookup = np.zeros((1, 1, 1), np.int32)
    return (channel, channel, channel, lookup)


def axis(z):
    return np.zeros((len(z), 2))


def test_window_partition():
    for n in (55, 129, 135, 155, 207, 343, 999, 1009):
        total = np.zeros(n)
        for i, j, w in windows(n):
            total[i:j] += w
            assert len(w) == j - i
        np.testing.assert_allclose(total, 1.0, atol=1.0e-7)


def test_exact_empty():
    base = np.ones((9, 9, 9), np.float32) * 2
    obs = np.zeros((0, 5), np.float32)
    cfg = replace(Settings(), membrane=0.0)
    field, iters, res = solve_slab(base, (2, 2, 2), axis, fields(), obs, cfg)
    np.testing.assert_array_equal(base, field)
    assert iters == res == 0


def test_ridge_and_shared_basis():
    # For a mark at the cell centre, all eight enclosing nodes must move
    # together. Each gets a weight of 1/8. Minimiser: d=(1/8)/(lambda+1/8).
    base = np.zeros((9, 9, 9), np.float32)
    obs = np.array([[14, 14, 14, 1, 1]], np.float32)
    cfg = replace(Settings(), membrane=0.0, ridge=0.125, tolerance=1.0e-7)
    field, _iters, res = solve_slab(base, (2, 2, 2), axis, fields(), obs, cfg)
    want = np.zeros_like(base)
    want[1:3, 1:3, 1:3] = 0.5
    np.testing.assert_allclose(field, want, atol=3.0e-6)
    assert res < 1.0e-5
    assert np.count_nonzero(base) == 0


def test_invalid_input():
    base = np.zeros((5, 5, 5), np.float32)
    obs = np.array([[14, 14, 14, 1, -1]], np.float32)
    with pytest.raises(ValueError, match="Negative"):
        solve_slab(base, (2, 2, 2), axis, fields(), obs, Settings())
    pts = np.array([[8, 1, 2], [8, 2, 2]], np.int32)
    with pytest.raises(ValueError, match="offsets"):
        _native.links(pts, np.array([0, 3]), np.array([0]), axis(np.arange(9)), *fields(), 4, 180)


def test_lifted_continuation():
    # A 400-vertex arc, broken into three nodes, crosses the branch cut.
    a = np.linspace(2.4, 3.9, 400)
    p = np.c_[a * 0 + 8, 100 + np.sin(a) * 75, 100 + np.cos(a) * 75].astype(np.int32)
    nodes, edges, w, marks = _native.links(
        p, np.array([0, len(a)]), np.array([0]), axis(np.arange(9)) + 100, *fields(), 4, 180
    )
    assert len(nodes) == 3
    continuation = edges[edges[:, 3] == 0]
    assert len(continuation) == 2
    i, j, k, _ = continuation.T
    assert np.sum(np.abs(k)) == 1
    # Ensure the signed increment cancels the one-turn azimuth change.
    turns = 13 - np.rint(nodes[:, 3] - nodes[0, 3])
    assert np.array_equal(turns[j] - turns[i], k)
    init = turns[marks[:, 8].astype(int)] + 0.01
    mu = lift(nodes, edges, w, marks, init)
    np.testing.assert_allclose(mu[j] - mu[i], k, atol=1.0e-4)


def test_targets_and_lattice_direction():
    base = np.broadcast_to(np.arange(33, dtype=np.float32), (33, 11, 33)).copy()
    marks = np.array([[82, 42, 42, 1, 0, 0, 0.082, -0.5, 0]], np.float32)
    obs = observations(
        base,
        (2, 2, 2),
        marks,
        np.array([10.0]),
        np.array([10.0]),
        (np.empty((0, 3)), np.empty((0,))),
        Settings(),
    )
    assert obs[0, 3] == pytest.approx(9.96)
    v = velocity(base, base + 0.25, Settings(), batch=7)
    y = velocity(base, base + 0.25, Settings(), batch=100)
    np.testing.assert_allclose(v, y)
    assert v[15, 5, 15, 0] > 0
    assert np.max(np.abs(v[..., 1:])) == 0
    assert np.max(np.abs(v[:2])) == 0
