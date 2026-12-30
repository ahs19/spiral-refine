"""Regression tests for the post hoc analyses and their provenance."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(path):
    return json.loads((RESULTS / path).read_bytes())


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_strength
    import strength_diagnostics

    return check_strength, strength_diagnostics


def test_run_length_is_between_endpoints_and_sign_breaks_it(scripts):
    _, diag = scripts
    v = np.r_[np.full(16, 0.5), np.full(17, -0.5), 0, np.full(15, 0.7)]
    arc = 0.125 * np.arange(len(v))
    assert diag.runs(v, 0.5, arc) == {
        "points": 33,
        "runs": 2,
        "longest_mm": 2.0,
        "total_mm": 3.875,
    }
    assert diag.runs(v, 1, arc)["runs"] == 0
    with pytest.raises(ValueError, match="Invalid sample"):
        diag.runs(v, 0.5, arc[:-1])


def test_angle_wrap_is_not_a_winding_change(scripts):
    _, diag = scripts

    def point(t):
        phi = 2 * np.pi * t
        return np.array([[0, np.sin(phi), np.cos(phi)]])

    t, _, w = diag.aligned(point(0.999), 1)
    u, _, v = diag.aligned(point(0.001), 1, t)
    assert (u - t).item() == pytest.approx(0.002)
    assert (v - w).item() == pytest.approx(-0.002)


def test_exact_draws_on_a_constant_effect(scripts):
    check, _ = scripts
    den = np.full((2, 2, 28), 100)
    num = den // 2
    num[1] += 5
    out = check.ordered_draws(num, den, [5, 5, 6, 6, 6])
    assert out["draws"] == 3125 and out["ci90_pp"] == pytest.approx([5, 5])
    with pytest.raises(ValueError, match="partition"):
        check.ordered_draws(num, den, [5] * 5)


def test_frozen_strength_analysis(scripts):
    check, _ = scripts
    out = check.check(RESULTS, RESULTS / "strength")
    assert out == read("strength/paired.json")
    diff = out["half_minus_full_equal_fibre_off_pp"]
    assert diff["mean"] == pytest.approx(-0.22647334)
    assert diff["ci90"][0] < 0 < diff["ci90"][1]
    assert out["reserved_f025"]["separate_z_ranges"]["ci90_pp"][0] > 1.9
    assert out["held_fibre_subsets"]["other_labels_beyond_32_L2"]["points"] == 2960
    all_rows = out["sustained"]["all"]["0.5"]
    assert all_rows["full"]["points"] == [3786, 3762]
    assert all_rows["full"]["runs"] == [148, 144]
    for seed in (1, 2):
        diag = read(f"strength/diagnostics{seed}.json")
        earlier = {r["seq"]: r for r in read(f"diagnostics/trace{seed}.json")["lines"]}
        for r in diag["lines"]:
            for key in ("0.5", "1.0"):
                assert [r[arm][key]["points"] for arm in ("reference", "full")] == [
                    x["16"] for x in earlier[r["seq"]]["runs"][key]
                ]
        peak = max(
            diag["lines"],
            key=lambda x: x["full"]["0.5"]["points"] - x["reference"]["0.5"]["points"],
        )
        assert peak["seq"] == "001051"
        assert (
            sum(p["stop"] - p["start"] for p in peak["intervals"]) == peak["full"]["0.5"]["points"]
        )
        assert {r["fixed_label"] for r in diag["lines"]} == {51}
        assert len(peak["intervals"]) == 2
        for arm in ("reference", "full"):
            abs_arm = read(f"diagnostics/absolute{seed}.json")["refined" if arm == "full" else arm]
            assert out["held_fibre_subsets"]["all"][arm]["hits"][seed - 1] == abs_arm["hit"]


def test_posthoc_geometry_matches_sources():
    score = read("scores/seed1_refined.json")
    local = read("contacts/local-resolution.json")
    original = read("contacts/atlas-combined.json")
    half = read("contacts/half-transfer.json")
    transfer = read("contacts/transfer.json")
    assert original["archive_sha256"] == local["selected_atlas_sha256"]
    assert half["input_grid"] == transfer["input_grid"]
    assert (
        local["correction_sha256"] == half["full_correction_sha256"] == score["correction_sha256"]
    )
    assert local["archived"] == {"triangle_pairs": 119, "beyond_incidence": 62, "nonincident": 57}
    assert [r["original_cell_pairs_contacting"] for r in local["full"]] == [37, 4, 0, 0, 0]
    assert [r["rectangles_with_any_contact"] for r in local["full"]] == [37, 5, 0, 0, 0]
    for arm in ("reference", "half"):
        assert not any(r["rectangles_with_any_contact"] for r in local[arm])
    assert half["quads"] == half["half"]["quads"] == transfer["moved"]["quads"] == 20582450
    assert [half["summary"][k]["pairs"] for k in ("reference", "half", "full")] == [27, 28, 388]
    assert half["half"]["confirmed_pairs"] == len(half["half"]["triangle_id_pairs"]) == 28


def test_strip_011_checked_both_ways(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "contacts"))
    from run import STRIP_011

    for arm in ("reference", "refined"):
        fixed = read(f"contacts/strip-011/{arm}.json")
        both = read(f"contacts/strip-011/{arm}-combined.json")
        assert fixed["asset_sha256"] == both["archive_sha256"] == STRIP_011
        assert "/v0.1.1/" in fixed["asset"]
        assert both["quads"] == 595968 and both["confirmed_pairs"] == 0
        assert fixed["diagonals"] == read(f"contacts/{arm}.json")["diagonals"]
