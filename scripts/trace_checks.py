"""Sampling phase, persistent within-line deviations and training proximity.

Exploratory diagnostics, separate from the frozen FR20 promotion test.
Use the unchanged fitted corrections. No fitting or threshold selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from spiral_refine.benchmark import dump
from spiral_refine.correction import Correction, Refined
from spiral_refine.data import Dataset
from spiral_refine.fr20 import FR20, TWO_PI, Z_BEGIN, Z_END, digest
from spiral_refine.metrics import DEVELOPMENT_Z

LENGTHS = (4, 8, 16)
CUTS = (0.5, 1.0)


def sustained(v, cut):
    """Contiguous signed deviations. Opposite signs always break a run."""
    labels = np.where(v >= cut, 1, np.where(v <= -cut, -1, 0))
    b = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(v)]
    n = np.diff(b)[labels[b[:-1]] != 0]
    return {str(k): int(n[n >= k].sum()) for k in LENGTHS}


def residuals(s, dr):
    angle = np.arctan2(s[:, 1], s[:, 2]) % TWO_PI
    w = (np.linalg.norm(s[:, 1:], axis=1) - np.unwrap(angle) / TWO_PI * dr) / dr
    if not np.all(np.isfinite(w)):
        raise ValueError("Nonfinite model result")
    return w - np.median(w)


def compare_pair(v, w):
    ok = np.abs(v) <= 3
    alt = np.abs(w) <= 3
    common = ok & alt
    edges = common[:-1] & common[1:]
    dv, dw = np.abs(np.diff(v)), np.abs(np.diff(w))
    return np.array(
        [
            len(v),
            ok.sum(),
            alt.sum(),
            (np.abs(v) < 0.25).sum(),
            (np.abs(w) < 0.25).sum(),
            edges.sum(),
            ((dv > 0.5) & edges).sum(),
            ((dw > 0.5) & edges).sum(),
            ((dv > 0.5) & (dw <= 0.5) & edges).sum(),
            ((dv <= 0.5) & (dw > 0.5) & edges).sum(),
        ],
        dtype=np.int64,
    )


def phases(counts):
    names = (
        "points",
        "base_scored",
        "new_scored",
        "base_hits",
        "new_hits",
        "common_edges",
        "base_jumps",
        "new_jumps",
        "removed",
        "introduced",
    )
    out = []
    for i, row in enumerate(counts):
        n, b, r, u, v, *_ = map(int, row)
        out.append(
            {
                "offset": i,
                **dict(zip(names, map(int, row), strict=True)),
                "quarter_pp": 100 * (v / r - u / b),
                "unconditional_pp": 100 * (v - u) / n,
            }
        )
    return out


def analyse(data, seed, correction_file):
    data.verify(["lines", "axis"])
    base = FR20(data.checkpoint(seed), data.file("axis"))
    if base.seed != seed:
        raise ValueError("Seed mismatch")
    model = Refined(base, Correction.load(correction_file))
    total = np.zeros((8, 10), dtype=np.int64)
    held = np.zeros_like(total)
    rows = []
    for path in sorted(data.group("lines")):
        pts = json.loads(path.read_text(encoding="utf8"))["line_points"]
        xyz = np.array([p["position"] if isinstance(p, dict) else p for p in pts]) / 4
        if not np.all((xyz[:, 2] >= Z_BEGIN + 2) & (xyz[:, 2] < Z_END - 2)):
            raise ValueError("This diagnostic assumes full trace coverage")
        z = xyz[::8, 2].mean()
        dev = bool(DEVELOPMENT_Z[0] <= z <= DEVELOPMENT_Z[1])
        pair = [f.to_spiral(xyz) for f in (base, model)]
        item = {"seq": path.stem.split("_")[-1], "development": dev, "z": float(z)}
        maxima = [0.0, 0.0]
        for phase in range(8):
            v, w = [residuals(s[phase::8], base.dr) for s in pair]
            scores = compare_pair(v, w)
            total[phase] += scores
            if not dev:
                held[phase] += scores
            for j, u in enumerate((v, w)):
                maxima[j] = max(maxima[j], float(np.abs(np.diff(u)).max()))
            if phase == 0:
                item["points"] = len(v)
                item["runs"] = {str(cut): [sustained(u, cut) for u in (v, w)] for cut in CUTS}
        item["max_step8"] = maxima
        rows.append(item)
        if len(rows) % 10 == 0:
            print("Lines", len(rows), flush=True)
    if len(rows) != 51:
        raise ValueError("Expected 51 lines")

    def aggregate(rows):
        out = {}
        for c in map(str, CUTS):
            out[c] = {}
            for k in map(str, LENGTHS):
                mat = np.array([[r[k] for r in row["runs"][c]] for row in rows])
                out[c][k] = {
                    "points": mat.sum(axis=0).tolist(),
                    "better": int((mat[:, 1] < mat[:, 0]).sum()),
                    "worse": int((mat[:, 1] > mat[:, 0]).sum()),
                }
        return out

    return {
        "seed": seed,
        "correction_sha256": digest(correction_file),
        "phases": phases(total),
        "held_phases": phases(held),
        "sustained": aggregate(rows),
        "held_sustained": aggregate([r for r in rows if not r["development"]]),
        "lines": rows,
    }


def proximity(data):
    data.verify(["anchors", "fibres"])
    train, held = [json.loads(data.file(k).read_text()) for k in ("anchors", "fibres")]
    a, b = [np.asarray([r["p"] for r in t], float) for t in (train, held)]
    d = cKDTree(a).query(b)[0]
    rounded = set(map(tuple, np.rint(a)))
    keys = [{r["source_fiber"] for r in t} for t in (train, held)]
    return {
        "training": len(a),
        "held": len(b),
        "shared_fibre_ids": len(keys[0] & keys[1]),
        "exact_shared_points": int((d == 0).sum()),
        "rounded_shared_points": sum(tuple(x) in rounded for x in np.rint(b)),
        "distance_L2_min_p05_median_p95_max": np.percentile(d, [0, 5, 50, 95, 100]).tolist(),
        "distance_L2_at_most": {str(x): int((d <= x).sum()) for x in (1, 4, 8, 16, 32, 64, 128)},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("runs/diagnostics"))
    p.add_argument("--seed", type=int, choices=(1, 2))
    p.add_argument("--correction", type=Path)
    a = p.parse_args()
    ds = Dataset(a.data)
    if a.seed is None:
        dump(a.out / "proximity.json", proximity(ds))
    elif a.correction:
        dump(a.out / f"trace{a.seed}.json", analyse(ds, a.seed, a.correction))
    else:
        p.error("Specify a matching correction with --seed")
