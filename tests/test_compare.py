import numpy as np
import pytest

from spiral_refine.compare import blocks, classify, paired_rate


def test_bootstrap_seed_pairing():
    rng = np.random.default_rng(244)
    q = rng.integers(0, 50, size=(2, 2, 51))
    q[1] = q[0] + [[1], [2]]
    den = np.full_like(q, 100)
    b = blocks(51, 10)
    assert [len(r) for r in b] == [5] * 9 + [6]
    report = paired_rate(q, den, b, rng, 200)
    assert report["mean"] == pytest.approx(1.5)
    np.testing.assert_allclose(report["ci90"], [1.5, 1.5])
    np.testing.assert_allclose(report["leave_one_group_out"], [1.5, 1.5])
    with pytest.raises(ValueError, match="partition"):
        paired_rate(q, den, b[:-1], rng, 10)


def test_guard_boundaries():
    lines = {"per_seed": [1.0, 1.5], "ci90": [0.2, 1.9], "ci90_5blocks": [0.2, 1.8]}
    off = {"per_seed": [-0.5, -1.0], "ci90": [-2.0, 0.99]}
    patches = {"mean": -0.5, "ci90": [-1.99, 3]}
    assert classify(lines, off, patches)["verdict"] == "PROMOTE (geometry route)"
    off["ci90"][1] = 1.0
    assert classify(lines, off, patches)["verdict"] == "NOT PROMOTED"
    off = {"per_seed": [-2.0, -2.5], "ci90": [-4.0, -1.0]}
    lines["per_seed"] = [0.4, 0.5]
    assert classify(lines, off, patches)["verdict"] == "PROMOTE (topology route)"
    lines["ci90_5blocks"] = [-0.1, 1.8]
    assert classify(lines, off, patches)["verdict"].startswith("INCONCLUSIVE")
