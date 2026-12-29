"""Rebuild the paired intervals from counts and patch heights, with NumPy only.

Run from a checkout with the archived results. No model code is imported
unless regenerating the patch heights from the original public metadata.
The calculation uses whole-block multiplicities rather than copying units.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def heights(root, out):
    from spiral_refine.data import Dataset

    data = Dataset(root)
    data.verify(["patch-metadata"])
    z = {}
    for path in data.group("patch-metadata"):
        box = read(path)["bbox"]
        z[path.parent.name] = 0.5 * (box[0][2] + box[1][2])
    if len(z) != 597:
        raise ValueError("Expected 597 patches")
    out.write_text(json.dumps(z, indent=2, sort_keys=True) + "\n", encoding="utf8")


def series(records, group, key, ident, order, subset=None):
    data = []
    ids = None
    for r in records:
        items = sorted(
            (x for x in r[group][key] if subset is None or x["subset"] == subset), key=order
        )
        names = [x[ident] for x in items]
        if ids is not None and ids != names:
            raise ValueError("Unpaired observations")
        if len(set(names)) != len(names):
            raise ValueError("Repeated identity")
        ids = names
        data.append(items)

    def field(name):
        return np.array([[t[name] for t in row] for row in data], float)

    return field


def interval(report, numer, denom, groups, rng=None, alt=False):
    if rng is None:
        rng = np.random.default_rng(0)
    n = len(groups)
    draws = rng.integers(n, size=(4000, n))
    counts = np.stack([(draws == i).sum(axis=1) for i in range(n)], axis=1)
    # Two deterministic checks use the full sample and all delete-one sets.
    copies = np.vstack([np.ones(n), 1 - np.eye(n), counts])

    def total(values):
        group_sums = np.column_stack([values[:, g].sum(axis=1) for g in groups])
        return copies @ group_sums.T

    rates = total(numer) / total(denom)
    delta = 100 * (rates[:, 2:] - rates[:, :2])
    pooled = delta.mean(axis=1)
    ci = np.percentile(pooled[1 + n :], [5, 95])
    if not alt:
        np.testing.assert_allclose(delta[0], report["per_seed"], atol=1e-8, rtol=0)
        leave = pooled[1 : 1 + n]
        np.testing.assert_allclose(
            [leave.min(), leave.max()], report["leave_one_group_out"], atol=1e-8, rtol=0
        )
    np.testing.assert_allclose(ci, report["ci90_5blocks" if alt else "ci90"], atol=1e-8, rtol=0)


def lineblocks(n, k):
    return np.split(np.arange(n), np.arange(1, k) * (n // k))


def check(folder, z):
    rows = [
        read(folder / f"seed{i}_{key}.json") for key in ("reference", "refined") for i in (1, 2)
    ]
    report = read(folder / "compared.json")
    for name, n in [(None, 51), ("held", 28), ("development", 23)]:
        t = series(rows, "lines", "per_line", "seq", lambda x: x["mean_z"], name)
        if t("points").shape != (4, n):
            raise ValueError("Unexpected line count")
        for radius in ["025", "05"]:
            for unconditional in [False, True] if name is None else [False]:
                num = t("n" + radius)
                den = t("points" if unconditional else "scored")
                metric = "f" + radius + ("_cens" if unconditional else "")
                value = (report[name] if name else report)[metric]
                interval(value, num, den, lineblocks(n, 5 if name else 10))
                if name is None:
                    interval(value, num, den, lineblocks(n, 5), alt=True)
        if name is None:
            interval(report["jumps_per_1k"], 10 * t("jumps"), t("scored"), lineblocks(51, 10))

    # Reproduce the exact random stream used for the published paired draws.
    rng = np.random.default_rng(0)
    rng.integers(5, size=(4000, 5))
    f = series(rows, "fibres", "per_fibre", "fibre", lambda x: x["fibre"])
    whole = np.arange(22).reshape(-1, 1)
    interval(report["held_off"], f("off") / f("n"), np.ones((4, 22)), whole, rng)
    interval(report["held_correct"], f("n") - f("off"), f("n"), whole)
    p = series(rows, "patches", "per_patch", "name", lambda x: x["name"])
    names = sorted(row["name"] for row in rows[0]["patches"]["per_patch"])
    if names != sorted(z):
        raise ValueError("Wrong patch heights")
    groups = np.array_split(np.argsort([z[k] for k in names]), 10)
    interval(report["held_patches"], p("satisfied"), p("quads"), groups, rng)
    print(f"{folder.name}   all 16 intervals and 12 leave-one-out ranges agree")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--heights", type=Path, default=Path("results/patch-z.json"))
    p.add_argument(
        "--prepare-from", type=Path, help="Regenerate heights from downloaded patch metadata"
    )
    args = p.parse_args()
    if args.prepare_from:
        heights(args.prepare_from, args.heights)
    z = read(args.heights)
    experiments = ["scores", "half", "villa"]
    if (args.results / "windows").is_dir():
        experiments.append("windows")
    for experiment in experiments:
        check(args.results / experiment, z)
