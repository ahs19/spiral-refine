"""Benchmark the same reference and refined model through the same scorer."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from .correction import Correction, Refined
from .data import SCORE, Dataset
from .fr20 import FR20, digest
from .metrics import Patches, load_lines, score_fibres, score_lines


def dump(path, record):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")


def reference_check(score, published):
    """Deviation from published results, without any correction or score adjustment."""
    published_lines = published["slice"]["windows"]["all"]["per_line"]
    actual = {r["seq"]: r for r in score["lines"]["per_line"]}
    delta = {}
    for key in ("n025", "n05", "points", "scored", "jumps"):
        values = [actual[r["seq"]][key] - r[key] for r in published_lines]
        delta[key] = sum(values)
        delta["absolute_differences_" + key] = sum(map(abs, values))
    counts = published["held_patches"]["patches"]
    changes = [
        r["satisfied"] - counts[r["name"]]["satisfied_area"] / 400
        for r in score["patches"]["per_patch"]
    ]
    delta["satisfied"] = sum(changes)
    delta["absolute_differences_satisfied"] = sum(map(abs, changes))
    delta["off"] = score["fibres"]["off"] - published["anchors_held"]["off"]
    if (
        delta["points"]
        or abs(delta["n025"]) > 30
        or abs(delta["off"]) > 5
        or abs(delta["satisfied"]) > 100
    ):
        raise ArithmeticError(f"Check baseline fidelity before continuing: {delta}")
    return delta


def evaluate(model, lines, fibres, train, patches):
    return {
        "lines": score_lines(model, lines),
        "fibres": score_fibres(model, fibres),
        "training": score_fibres(model, train),
        "patches": patches.score(model),
    }


def as_protocol(score):
    """Input fields for the December promote.py and frozen s1_decide.py.

    This is a statistics interchange file, not an upstream training result.
    Every line point on the fixed 51 traces is inside the reference Z span.
    """
    lines = score["lines"]
    counts = [
        {
            "seq": r["seq"],
            "points": r["points"],
            "inside": r["points"],
            "outside": 0,
            "scored": r["scored"],
            "off_model": r["points"] - r["scored"],
            "n025": r["n025"],
            "n05": r["n05"],
            "jumps": r["jumps"],
        }
        for r in lines["per_line"]
    ]

    def anchors(key):
        info = score[key]
        return {
            "equal_fiber_off_rate": info["equal_fibre_off"],
            "fibers": {
                r["fibre"]: {"evaluated": r["n"], "off": r["off"]} for r in info["per_fibre"]
            },
        }

    patches = score["patches"]
    return {
        "source": "spiral-refine CPU re-score",
        "slice": {
            "min_points": 200,
            "windows": {"all": {"per_line": counts, "f025": lines["all"]["f025"]}},
        },
        "anchors_train": anchors("training"),
        "anchors_held": anchors("fibres"),
        "held_patches": {
            "fraction": patches["fraction"],
            "patches": {
                r["name"]: {
                    "satisfied_area": r["satisfied"] * 400,
                    "frozen_area": r["quads"] * 400,
                    "present": True,
                }
                for r in patches["per_patch"]
            },
        },
    }


def benchmark(data: Dataset, seed, out, correction_path=None, progress=print):
    """Score both arms unless only the baseline was requested."""
    from .fr20 import Z_BEGIN, Z_END

    t0 = time.monotonic()
    out = Path(out)
    if correction_path is None and any(
        (folder / f"seed{seed}_refined.json").exists() for folder in (out, out / "protocol")
    ):
        raise ValueError("Existing refined scores for this seed. Use a new baseline directory.")
    data.verify([*SCORE, "anchors"])
    base = FR20(data.checkpoint(seed), data.file("axis"))
    lines = load_lines(data)
    if not all(np.all((p[:, 2] >= Z_BEGIN + 2) & (p[:, 2] < Z_END - 2)) for _, p in lines):
        raise ValueError("Unexpected points outside reference span.")
    fibres = json.loads(data.file("fibres").read_text())
    train = json.loads(data.file("anchors").read_text())
    patches = Patches.read(data)
    arms = {"reference": base}
    if correction_path:
        arms["refined"] = Refined(base, Correction.load(correction_path))
    for name, model in arms.items():
        progress(f"Scoring seed {seed}, {name}")
        score = evaluate(model, lines, fibres, train, patches)
        if name == "reference":
            published = next(p for p in data.group("scores") if f"s{seed}" in p.parts)
            score["minus_published"] = reference_check(score, json.loads(published.read_text()))
        score.update(
            seed=seed,
            arm=name,
            checkpoint_sha256=base.sha256,
            correction_sha256=digest(Path(correction_path)) if name == "refined" else None,
        )
        path = out / f"seed{seed}_{name}.json"
        dump(path, score)
        dump(out / "protocol" / path.name, as_protocol(score))
        progress(
            f"{name} f025={score['lines']['all']['f025']:.5f}, "
            f"patches={score['patches']['fraction']:.5f}, "
            f"fibre-off={score['fibres']['equal_fibre_off']:.5f}."
        )
    progress(f"Elapsed {time.monotonic() - t0:.1f}s on {platform.machine()}.")
