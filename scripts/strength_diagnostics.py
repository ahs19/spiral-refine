"""Post hoc, same-scan diagnostics at zero, half and full fitted velocity.

The main test remains the published two-seed comparison. No weights or
thresholds are selected here. Report selected cases alongside all lines.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from absolute import project
from physical import angles
from scipy.spatial import cKDTree
from trace_checks import residuals, sustained

from spiral_refine.benchmark import dump
from spiral_refine.correction import Correction, Refined
from spiral_refine.data import Dataset
from spiral_refine.fr20 import FR20, digest
from spiral_refine.metrics import DEVELOPMENT_Z, score_fibres
from spiral_refine.strength import half_strength
from spiral_refine.surface import VOXEL_UM


def runs(v, cut, arc):
    """One run per uninterrupted sign, using actual arc length between sample endpoints."""
    if len(v) != len(arc) or not len(v) or not np.isfinite([v, arc]).all():
        raise ValueError("Invalid sample or length")
    labels = (v >= cut).astype(int) - (v <= -cut).astype(int)
    edges = np.r_[0, np.flatnonzero(np.diff(labels)) + 1, len(v)]
    intervals = [
        (int(lo), int(hi), int(labels[lo]))
        for lo, hi in itertools.pairwise(edges)
        if labels[lo] and hi - lo >= 16
    ]
    samples = sum(hi - lo for lo, hi, _ in intervals)
    if samples != sustained(v, cut)["16"]:
        raise ValueError("Sample counts differ from trace_checks")
    spans = [arc[hi - 1] - arc[lo] for lo, hi, _ in intervals]
    return {
        "points": samples,
        "runs": len(intervals),
        "longest_mm": round(float(max(spans, default=0)), 6),
        "total_mm": round(float(sum(spans)), 6),
    }


def aligned(sp, dr, reference=None):
    """Match the same angular branch at each trace sample before subtracting a common centre."""
    turn = angles(sp)
    if reference is None:
        turn = np.unwrap(turn, period=1.0)
    else:
        turn += np.rint(reference - turn)
        if abs(reference - turn).max() >= 0.5:
            raise ValueError("Ambiguous angular alignment")
    radius = np.linalg.norm(sp[:, 1:].astype(float), axis=1)
    return turn, radius, radius / dr - turn


def highlight(profiles, arc, points):
    """All intervals of the largest increase case, without duplicate padding."""
    v = profiles["full"][0]
    signs = (v >= 0.5).astype(int) - (v <= -0.5).astype(int)
    bounds = np.r_[0, np.flatnonzero(np.diff(signs)) + 1, len(v)]
    sections = []
    for a, b in itertools.pairwise(bounds):
        if not signs[a] or b - a < 16:
            continue
        lo, hi = max(0, a - 25), min(points, b + 25)
        part = {
            "start": int(a),
            "stop": int(b),
            "offset": int(lo),
            "length_mm": round(float(arc[b - 1] - arc[a]), 6),
            "arc_mm": arc[lo:hi].round(6).tolist(),
        }
        for name, (residual, projection) in profiles.items():
            part[name] = {
                "centred": residual[lo:hi].astype(float).round(7).tolist(),
                "fixed_projection_um": projection[lo:hi].astype(float).round(5).tolist(),
                "interval_mean_um": float(np.mean(projection[a:b])),
            }
        sections.append(part)
    return sections


def lines(ds, models):
    rows = []
    for path in sorted(ds.group("lines")):
        raw = json.loads(path.read_bytes())["line_points"]
        xyz = np.array([p["position"] if isinstance(p, dict) else p for p in raw]) / 4
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))] * VOXEL_UM / 1000
        z = float(xyz[::8, 2].mean())
        row = {
            "seq": path.stem.split("_")[-1],
            "mean_z_L2": z,
            "points": len(arc[::8]),
            "held": not DEVELOPMENT_Z[0] <= z <= DEVELOPMENT_Z[1],
        }
        t0 = None
        profiles = {}
        for name, model in models.items():
            sp = model.to_spiral(xyz)[::8]
            values = residuals(sp, model.dr)
            row[name] = {str(cut): runs(values, cut, arc[::8]) for cut in (0.5, 1.0)}
            t, r, w = aligned(sp, model.dr, t0)
            if t0 is None:
                t0 = t
                centre = float(np.median(w))
                label = int(np.rint(centre))
                row["fixed_label"] = label
            row[name]["median_offset"] = float(np.median(w) - centre)
            row[name]["common_median"] = runs(w - centre, 0.5, arc[::8])
            row[name]["common_integer"] = runs(w - label, 0.5, arc[::8])
            if row["seq"] == "001051":
                ideal = sp.copy()
                ideal[:, 1:] *= (model.dr * (label + t) / r)[:, None]
                distance = np.linalg.norm(model.to_scan(ideal) - xyz[::8], axis=1) * VOXEL_UM
                profiles[name] = values, distance
        if profiles:
            row["intervals"] = highlight(profiles, arc[::8], row["points"])
        rows.append(row)
    if len(rows) != 51 or sum(r["held"] for r in rows) != 28:
        raise ValueError("Wrong line population")
    return rows


def fibres(ds, models):
    held, train = [json.loads(ds.file(k).read_bytes()) for k in ("fibres", "anchors")]
    p = np.array([r["p"] for r in held], dtype=np.float32)
    ids = np.array([r["source_fiber"] for r in held])
    w = np.array([r["w_cont"] for r in held], dtype=float)
    label = np.array([r["wind_a"] for r in held])
    near = cKDTree([r["p"] for r in train]).query(p.astype(float))[0]
    if len(p) != 3522 or len(set(ids)) != 22 or np.any(near == 0):
        raise ValueError("Unexpected fibre population")
    # wind_a is supplied with the held records. It is not a label for a trace.
    outside = (label < 49) | (label > 53)
    subsets = {
        "all": np.ones(len(p), dtype=bool),
        "label_49_to_53": ~outside,
        "other_labels": outside,
        "beyond_32_L2": near > 32,
        "other_labels_beyond_32_L2": outside & (near > 32),
    }
    target = None
    out = {}
    for name, model in models.items():
        labels, result = project(model, p, w, target)
        if target is None:
            target = labels
        official = score_fibres(model, held)
        if int(result["off"].sum()) != official["off"]:
            raise ValueError("Disagreement with held fibre score")
        out[name] = {}
        for key, mask in subsets.items():
            rows = []
            for k in sorted(set(ids[mask])):
                pick = mask & (ids == k)
                rows.append(
                    {
                        "id": str(k),
                        "n": int(pick.sum()),
                        "off": int(result["off"][pick].sum()),
                        "hits": int(result["hit"][pick].sum()),
                        "distance_sum_L2": float(result["d"][pick].sum(dtype=float)),
                    }
                )
            out[name][key] = rows
    return {
        "label_min_max": [int(label.min()), int(label.max())],
        "distinct_labels": len(set(label)),
        "arms": out,
    }


def measure(ds, seed, correction):
    ds.verify(["axis", "lines", "fibres", "anchors"])
    base = FR20(ds.checkpoint(seed), ds.file("axis"))
    if base.seed != seed:
        raise ValueError("Wrong seed")
    field = Correction.load(correction).require_full()
    models = {
        "reference": base,
        "half": Refined(base, half_strength(field)),
        "full": Refined(base, field),
    }
    return {
        "scan": "PHerc0332 20251211183505",
        "seed": seed,
        "checkpoint_sha256": base.sha256,
        "correction_sha256": digest(correction),
        "voxel_um": VOXEL_UM,
        "lines": lines(ds, models),
        "fibres": fibres(ds, models),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=(1, 2), required=True)
    p.add_argument("--correction", type=Path, required=True, help="Full-strength field")
    args = p.parse_args()
    path = args.out / f"diagnostics{args.seed}.json"
    if path.exists():
        raise FileExistsError(path)
    dump(path, measure(Dataset(args.data), args.seed, args.correction))
