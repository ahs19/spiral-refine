"""Post hoc checks of the line split and patch weighting on the same scan.

The default run needs only the repository and NumPy. With --data, independently
rebuild the height ranges from verified trace files, including unsampled points.
No model or threshold is fitted in this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def extents(data):
    from spiral_refine.data import Dataset

    ds = Dataset(data)
    ds.verify(["lines"])
    result = {}
    for f in sorted(ds.group("lines")):
        trace = read(f)
        seq = f.stem.split("_")[-1]
        if seq in result or int(seq) != int(trace["sequence"]):
            raise ValueError(f"Unexpected line identifier in {f.name}")
        pts = trace["line_points"]
        z = np.asarray([(p["position"] if isinstance(p, dict) else p)[2] for p in pts]) / 4
        if not np.isfinite(z).all():
            raise ValueError(f"Non-finite height in {f.name}")
        result[seq] = {
            "min_z": float(z.min()),
            "max_z": float(z.max()),
            "mean_z_sample": round(float(z[::8].mean()), 8),
            "samples": len(z[::8]),
            "samples_in_band": int(((z[::8] >= 2900) & (z[::8] <= 3540)).sum()),
        }
    return result


def subsets(spans):
    dev = {k for k, r in spans.items() if 2900 <= r["mean_z_sample"] <= 3540}
    if len(spans) != 51 or len(dev) != 23:
        raise ValueError("Unexpected development split")
    lo = min(spans[k]["min_z"] for k in dev)
    hi = max(spans[k]["max_z"] for k in dev)
    held = sorted(set(spans) - dev, key=lambda k: spans[k]["mean_z_sample"])

    def outside(a, b):
        return [k for k in held if spans[k]["max_z"] < a or spans[k]["min_z"] > b]

    return (lo, hi), {
        "reserved": held,
        "outside_nominal_band": outside(2900, 3540),
        "outside_development_extent": outside(lo, hi),
    }


def paired(records, ids, groups, *, patch=False):
    # Columns are reference 1, reference 2, refined 1, refined 2.
    def series(key):
        return np.array([[arm[k][key] for arm in records] for k in ids], dtype=float)

    if patch:
        numerator = series("satisfied") / series("quads")
        denominator = np.ones_like(numerator)
    else:
        numerator, denominator = series("n025"), series("scored")
    if np.any(denominator <= 0) or not np.all((0 <= numerator) & (numerator <= denominator)):
        raise ValueError("Unexpected per-unit counts")

    def effects(a, b):
        rate = a / b
        return (rate[..., 2:] - rate[..., :2]) * 100

    changes = effects(numerator.sum(axis=0), denominator.sum(axis=0))
    individual = effects(numerator, denominator)
    n = len(groups)
    draws = np.random.default_rng(0).integers(n, size=(4000, n))

    def resample(values):
        sums = np.array([values[g].sum(axis=0) for g in groups])
        return sums[draws].sum(axis=1)

    boot = effects(resample(numerator), resample(denominator)).mean(axis=1)
    return {
        "units": len(ids),
        "mean_pp": float(changes.mean()),
        "per_seed_pp": changes.tolist(),
        "ci90_pp": np.percentile(boot, (5, 95)).tolist(),
        "better": (individual > 0).sum(axis=0).tolist(),
        "worse": (individual < 0).sum(axis=0).tolist(),
        "tied": (individual == 0).sum(axis=0).tolist(),
    }


def check(root, spans):
    extent, split = subsets(spans)
    held = split["reserved"]
    z = read(root / "patch-z.json")
    lines, patches = [], []
    for arm in ("reference", "refined"):
        for seed in (1, 2):
            rec = read(root / "scores" / f"seed{seed}_{arm}.json")
            ls = {r["seq"]: r for r in rec["lines"]["per_line"]}
            ps = {r["name"]: r for r in rec["patches"]["per_patch"]}
            if (rec["seed"], rec["arm"]) != (seed, arm):
                raise ValueError("Unexpected score identity")
            if set(ls) != set(spans) or len(rec["lines"]["per_line"]) != 51:
                raise ValueError("Missing or duplicate line")
            if set(ps) != set(z) or len(rec["patches"]["per_patch"]) != len(z) or len(z) != 597:
                raise ValueError("Missing or duplicate patch")
            for k, r in ls.items():
                if (
                    r["points"] != spans[k]["samples"]
                    or abs(r["mean_z"] - spans[k]["mean_z_sample"]) > 1e-6
                    or r["subset"] != ("held" if k in held else "development")
                ):
                    raise ValueError(f"Unexpected sample or split for {k}")
            if patches and any(r["quads"] != patches[0][k]["quads"] for k, r in ps.items()):
                raise ValueError("Inconsistent patch counts")
            lines.append(ls)
            patches.append(ps)
    result = {
        "development_full_z_l2": list(extent),
        "reserved_samples_in_nominal_band": sum(spans[k]["samples_in_band"] for k in held),
    }
    for name, ids in split.items():
        size = len(ids) // 5
        groups = np.split(np.arange(len(ids)), np.arange(1, 5) * size)
        report = paired(lines, ids, groups)
        report["excluded_from_reserved"] = sorted(set(held) - set(ids))
        report["points"] = sum(spans[k]["samples"] for k in ids)
        report["jumps_by_seed"] = [
            [sum(lines[a][k]["jumps"] for k in ids) for a in (i, i + 2)] for i in range(2)
        ]
        result[name] = report
    ids = sorted(z)
    blocks = np.array_split(np.argsort([z[k] for k in ids]), 10)
    result["equal_patch_weights"] = paired(patches, ids, blocks, patch=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--data", type=Path, help="Check the height table against the original lines")
    args = p.parse_args()
    saved = read(args.results / "transfer" / "line-extents.json")
    if args.data and extents(args.data) != saved:
        raise ValueError("The original lines disagree with the bundled height table")
    print(json.dumps(check(args.results, saved), indent=2, allow_nan=False))
