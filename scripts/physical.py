"""Scan-space projection onto one fixed winding per line. Exploratory only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from spiral_refine.benchmark import dump
from spiral_refine.compare import blocks, paired_rate
from spiral_refine.correction import Correction, Refined
from spiral_refine.data import Dataset
from spiral_refine.fr20 import FR20, TWO_PI, digest
from spiral_refine.metrics import DEVELOPMENT_Z, load_lines
from spiral_refine.surface import VOXEL_UM


def angles(sp):
    return np.arctan2(sp[:, 1].astype(float), sp[:, 2].astype(float)) / TWO_PI % 1.0


def project(model, p, t0=None, label=None):
    """Inverse radial projection in the model. Not a closest-point search."""
    sp = model.to_spiral(p)
    t = angles(sp)
    if t0 is None:
        t = np.unwrap(t, period=1.0)
    else:
        t += np.rint(t0 - t)
    r = np.linalg.norm(sp[:, 1:].astype(float), axis=1)
    own = int(np.rint(np.median(r / model.dr - t)))
    target = own if label is None else label
    if np.min(target + t) <= 0 or np.min(r) <= 0:
        raise ValueError("Projection crosses axis")
    ideal = sp.copy()
    ideal[:, 1:] = sp[:, 1:] * (model.dr * (target + t) / r)[:, None]
    q = model.to_scan(ideal)
    recovered = model.to_scan(sp)
    errors = np.stack([np.linalg.norm(x - p, axis=1) for x in (q, recovered)])
    if not np.isfinite(errors).all():
        raise ValueError("Nonfinite projection")
    return t, own, errors


def summary(v):
    return {
        "n": len(v),
        "sum": float(v.sum()),
        "mean": float(np.mean(v)),
        **dict(
            zip(
                ("median", "p90", "p95", "max"),
                map(float, np.percentile(v, [50, 90, 95, 100])),
                strict=True,
            )
        ),
    }


def paired(base, other, p):
    t, k, a = project(base, p)
    u, j, b = project(other, p, t, k)
    return {
        "fixed_label": k,
        "corrected_own_label": j,
        "max_azimuth_change": float(np.max(np.abs(t - u))),
    }, np.stack([a, b])


def summarise(x):
    return {
        arm: {"projection": summary(e[0]), "roundtrip": summary(e[1])}
        for arm, e in zip(("reference", "refined"), x, strict=True)
    }


def measure(ds, seed, correction):
    ds.verify(["axis", "lines"])
    base = FR20(ds.checkpoint(seed), ds.file("axis"))
    other = Refined(base, Correction.load(correction))
    if base.seed != seed:
        raise ValueError("Seed mismatch")
    rows = []
    values = []
    for name, p in load_lines(ds):
        stats, pair = paired(base, other, p)
        z = float(p[:, 2].mean())
        group = "development" if DEVELOPMENT_Z[0] <= z <= DEVELOPMENT_Z[1] else "held"
        rows.append({"seq": name, "z": z, "subset": group, **stats, **summarise(pair)})
        values.append(pair)
        if len(rows) % 10 == 0:
            print("Lines", len(rows), flush=True)
    if len(rows) != 51 or sum(r["subset"] == "held" for r in rows) != 28:
        raise ValueError("Unexpected split")
    rep = {
        "seed": seed,
        "correction_sha256": digest(correction),
        "units": "L2 voxels",
        "micrometres_per_voxel": VOXEL_UM,
        "lines": rows,
        "changed_labels": sum(r["fixed_label"] != r["corrected_own_label"] for r in rows),
    }
    for group in ("all", "held", "development"):
        ids = [i for i, r in enumerate(rows) if group == "all" or r["subset"] == group]
        data = np.concatenate([values[i] for i in ids], axis=2)
        rep[group] = summarise(data)
        rep[group]["lines_improved"] = sum(
            bool(values[i][0, 0].mean() > values[i][1, 0].mean()) for i in ids
        )
    return rep


def compare(reports):
    result = {}
    for group in ("all", "held", "development"):
        arms = []
        for rep in reports:
            rows = sorted(
                [r for r in rep["lines"] if group == "all" or r["subset"] == group],
                key=lambda r: r["z"],
            )
            arms.append(rows)
        for r, t in zip(*arms, strict=True):
            if (r["seq"], r["z"]) != (t["seq"], t["z"]):
                raise ValueError("Unpaired lines")

        def matrix(key, arms=arms):
            return np.array(
                [
                    [[r[a]["projection"][key] for r in rows] for rows in arms]
                    for a in ("reference", "refined")
                ]
            )

        n = matrix("n")
        if not np.all(n == n[0, 0]):
            raise ValueError("Unpaired counts")
        # paired_rate scales by 100. Undo this to return to L2 units.
        dr = paired_rate(
            matrix("sum"),
            n,
            blocks(len(arms[0]), 10 if group == "all" else 5),
            np.random.default_rng(0),
            4000,
        )
        result[group] = {k: (np.asarray(v) / 100).tolist() for k, v in dr.items()}
    return {
        "units": "L2 voxels, refined minus reference, change in mean projection error",
        **result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("runs/diagnostics"))
    p.add_argument("--seed", choices=(1, 2), type=int)
    a = p.parse_args()
    if a.seed:
        dump(
            a.out / f"physical{a.seed}.json",
            measure(Dataset(a.data), a.seed, a.runs / f"seed{a.seed}.npz"),
        )
    else:
        out = compare([json.loads((a.out / f"physical{i}.json").read_text()) for i in (1, 2)])
        dump(a.out / "physical.json", out)
        print(json.dumps(out, indent=2))
