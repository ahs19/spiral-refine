"""Exploratory spatial residuals at the published held fibre winding labels.

The primary absolute test remains the binary equal-fibre off rate. The
additional 0.45 turn / 6 voxel threshold is a diagnostic on fibre points.
No annotation or metric from this script is used in the fit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from spiral_refine.benchmark import dump
from spiral_refine.compare import paired_rate
from spiral_refine.correction import Correction, Refined
from spiral_refine.data import Dataset
from spiral_refine.fr20 import FR20, TWO_PI, digest
from spiral_refine.metrics import score_fibres
from spiral_refine.surface import VOXEL_UM


def project(model, xyz, w, reference=None):
    s = model.to_spiral(xyz)
    phi = np.arctan2(s[:, 1], s[:, 2]) % TWO_PI
    t = phi.astype(float) / TWO_PI
    r = np.linalg.norm(s[:, 1:], axis=1)
    q = np.maximum(0, r - phi / TWO_PI * model.dr) / model.dr
    own = np.rint(w - t)
    rejected = np.abs(w - t - own) > 0.4
    off = rejected | (np.abs(q - own) >= 0.5)
    if reference is None:
        target = own
    else:
        a, k = reference
        target = k + np.rint(a - t)
    if (r <= 0).any() or ((target + t) <= 0).any():
        raise ValueError("Undefined radial direction")
    scaled = s.copy()
    scaled[:, 1:] = s[:, 1:] * (((target + t) * model.dr / r)[:, None])
    d = np.linalg.norm(model.to_scan(scaled) - xyz, axis=1)
    back = np.linalg.norm(model.to_scan(s) - xyz, axis=1)
    if not np.isfinite([d, back, q]).all():
        raise ValueError("Nonfinite projection")
    agreed = target == own
    hit = (np.abs(q - target) <= 0.45) & (d <= 6) & ~rejected
    return (t, target), {
        "d": d,
        "back": back,
        "off": off,
        "rejected": rejected,
        "hit": hit,
        "agreed": agreed,
    }


def summary(d):
    return {
        "n": len(d),
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "p95": float(np.percentile(d, 95)),
        "max": float(d.max()),
    }


def measure(data, seed, path):
    data.verify(["axis", "fibres"])
    records = json.loads(data.file("fibres").read_text(encoding="utf8"))
    p = np.array([v["p"] for v in records], dtype="f4")
    w = np.array([v["w_cont"] for v in records], float)
    ids = np.array([v["source_fiber"] for v in records])
    keys = np.unique(ids)
    if len(keys) != 22 or len(p) != 3522:
        raise ValueError("Wrong population")
    base = FR20(data.checkpoint(seed), data.file("axis"))
    other = Refined(base, Correction.load(path))
    ref, a = project(base, p, w)
    _, b = project(other, p, w, ref)
    both = ~a["rejected"] & ~b["rejected"]
    result = {
        "units": "L2 voxels",
        "seed": seed,
        "L2_micrometres": VOXEL_UM,
        "correction_sha256": digest(path),
    }
    for name, model, row in (("reference", base, a), ("refined", other, b)):
        official = score_fibres(model, records)
        per = []
        for key in keys:
            m = ids == key
            shared = both & m
            per.append(
                {
                    "id": str(key),
                    "n": int(m.sum()),
                    "off": int(row["off"][m].sum()),
                    "mean": float(row["d"][m].mean()),
                    "sum": float(row["d"][m].sum(dtype=float)),
                    "hit_rate": float(row["hit"][m].mean()),
                    "shared_n": int(shared.sum()),
                    "shared_mean": float(row["d"][shared].mean()) if shared.any() else None,
                }
            )
        if [v["off"] for v in per] != [v["off"] for v in official["per_fibre"]]:
            raise ValueError("Off counts differ from the package")
        result[name] = {
            "pooled": summary(row["d"]),
            "roundtrip": summary(row["back"]),
            "rejections": int(row["rejected"].sum()),
            "off": int(row["off"].sum()),
            "different_target": int((~row["agreed"]).sum()),
            "hit": int(row["hit"].sum()),
            "equal_fibre_mean": float(np.mean([r["mean"] for r in per])),
            "equal_fibre_hit_rate": float(np.mean([r["hit_rate"] for r in per])),
            "shared": summary(row["d"][both]),
            "fibres": per,
        }
    return result


def compare(files):
    ids = [
        [(r["id"], r["n"]) for r in rec[a]["fibres"]]
        for rec in files
        for a in ("reference", "refined")
    ]
    if not all(v == ids[0] for v in ids) or [rec["seed"] for rec in files] != [1, 2]:
        raise ValueError("Unpaired fibres")

    def array(name):
        return np.array(
            [
                [[r[name] for r in rec[a]["fibres"]] for rec in files]
                for a in ("reference", "refined")
            ],
            float,
        )

    groups = np.split(np.arange(22), 22)
    ones = np.ones_like(array("mean"))
    out = {
        "units": "L2 voxels for distance, percentage points for hit rate. Refined minus reference."
    }
    for key, m, den in (
        ("equal_fibre", "mean", ones),
        ("pooled", "sum", array("n")),
        ("hit_pp", "hit_rate", ones),
        ("common_accepted_equal_fibre", "shared_mean", ones),
    ):
        data = array(m)
        if not np.all(np.isfinite(data)):
            if m == "shared_mean":
                out[key] = None
                continue
            raise ValueError("Nonfinite mean")
        r = paired_rate(data, den, groups, np.random.default_rng(0), 4000)
        out[key] = {
            k: (np.asarray(v) / (1 if m == "hit_rate" else 100)).tolist() for k, v in r.items()
        }
    delta = array("mean")[1] - array("mean")[0]
    out["fibres_improved_per_seed"] = (delta < 0).sum(axis=1).tolist()
    out["fibres_improved_seed_average"] = int((delta.mean(axis=0) < 0).sum())
    out["fibres_worse_seed_average"] = int((delta.mean(axis=0) > 0).sum())
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("runs/diagnostics"))
    args = p.parse_args()
    rows = []
    for seed in [1, 2]:
        row = measure(Dataset(args.data), seed, args.runs / f"seed{seed}.npz")
        dump(args.out / f"absolute{seed}.json", row)
        rows.append(row)
        print(
            seed,
            [
                (r["off"], r["rejections"], r["different_target"], r["equal_fibre_mean"])
                for r in (row["reference"], row["refined"])
            ],
        )
    report = compare(rows)
    dump(args.out / "absolute.json", report)
    print(json.dumps(report, indent=2))
