"""Regression tests for the frozen comparison population and transfer analysis."""

from pathlib import Path

import numpy as np
import pytest

from scripts.check_transfer import check, read
from spiral_refine.benchmark import benchmark
from spiral_refine.compare import validate_score

RESULTS = Path(__file__).resolve().parents[1] / "results"


@pytest.mark.parametrize("part", [".", "protocol"])
def test_baseline_only_refuses_to_pair_with_old_correction(tmp_path, part):
    file = tmp_path / part / "seed1_refined.json"
    file.parent.mkdir(exist_ok=True)
    file.write_text("saved")
    with pytest.raises(ValueError, match="Existing refined scores"):
        benchmark(None, 1, tmp_path)
    assert file.read_text() == "saved"


def test_archived_arms_match_the_frozen_comparison():
    for experiment in ("scores", "half", "villa", "windows"):
        for seed in (1, 2):
            for arm in ("reference", "refined"):
                record = read(RESULTS / experiment / f"seed{seed}_{arm}.json")
                validate_score(record, seed, arm)


@pytest.mark.parametrize(
    "kind",
    [
        "checkpoint",
        "no_correction",
        "missing_fibre",
        "replacement_fibre",
        "repeat_trace",
        "missing_patch",
        "negative_patch",
        "wrong_subset",
        "impossible_trace",
        "wrong_size",
        "invalid_height",
    ],
)
def test_invalid_comparison_fails_before_bootstrap(kind):
    r = read(RESULTS / "scores" / "seed1_refined.json")
    lines = r["lines"]["per_line"]
    fibres = r["fibres"]["per_fibre"]
    patches = r["patches"]["per_patch"]
    if kind == "checkpoint":
        r["checkpoint_sha256"] = "f" * 64
    elif kind == "no_correction":
        r["correction_sha256"] = None
    elif kind == "missing_fibre":
        fibres.pop()
    elif kind == "replacement_fibre":
        fibres[0]["fibre"] = "other.json"
    elif kind == "repeat_trace":
        lines[8] = dict(lines[7])
    elif kind == "missing_patch":
        patches.pop()
    elif kind == "negative_patch":
        patches[0]["satisfied"] = -1
    elif kind == "wrong_subset":
        lines[0]["subset"] = "development"
    elif kind == "impossible_trace":
        lines[0]["n025"] = lines[0]["scored"] + 1
    elif kind == "wrong_size":
        fibres[0]["n"] += 1
    elif kind == "invalid_height":
        lines[0]["mean_z"] = float("nan")
    with pytest.raises(ValueError):
        validate_score(r, 1, "refined")


def test_supplementary_transfer_checks():
    table = read(RESULTS / "transfer" / "line-extents.json")
    actual = check(RESULTS, table)
    expected = read(RESULTS / "transfer" / "summary.json")
    assert actual["reserved_samples_in_nominal_band"] == 1853
    assert actual["outside_development_extent"]["units"] == 23
    for label in (
        "reserved",
        "outside_nominal_band",
        "outside_development_extent",
        "equal_patch_weights",
    ):
        for k, x in actual[label].items():
            y = expected[label][k]
            if k.endswith("_pp"):
                np.testing.assert_allclose(x, y, rtol=0, atol=1e-9)
            else:
                assert x == y
    table["001001"]["samples"] += 1
    with pytest.raises(ValueError, match="Unexpected sample"):
        check(RESULTS, table)
