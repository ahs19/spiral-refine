"""Replay post hoc strength and gap checks using the frozen comparison records.

Combine the original score files for the inferential comparisons. Use a
separate set of same-build projections for the exploratory subsets and runs.
No original metrics, model settings or split identifiers are changed.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

# Also run directly from a clean, uninstalled source checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spiral_refine.compare import paired_rate, validate_score

ARMS = ("reference", "half", "full")
SEEDS = (1, 2)


def read(path):
    return json.loads(path.read_bytes())


def ordered_draws(num, den, sizes):
    """Exhaust the 5**5 ordered block resamples. Average paired seed changes."""
    if (
        len(sizes) != 5
        or min(sizes) < 1
        or sum(sizes) != num.shape[-1]
        or num.shape != den.shape
        or np.any(den <= 0)
    ):
        raise ValueError("Invalid partition or counts")
    starts = np.cumsum([0, *sizes[:-1]])
    draws = np.array(list(itertools.product(range(5), repeat=5)))

    def sampled(x):
        return np.add.reduceat(x, starts, axis=-1)[..., draws].sum(axis=-1)

    rates = sampled(num) / sampled(den)
    effect = 100 * (rates[1] - rates[0]).mean(axis=0)
    return {
        "sizes": sizes,
        "draws": len(draws),
        "ci90_pp": np.percentile(effect, (5, 95)).tolist(),
        "ci95_pp": np.percentile(effect, (2.5, 97.5)).tolist(),
    }


def reserved(records):
    ordered = []
    for arm in ("reference", "full"):
        for score in records[arm]:
            rows = sorted(
                (r for r in score["lines"]["per_line"] if r["subset"] == "held"),
                key=lambda r: r["mean_z"],
            )
            if ordered and [(r["seq"], r["mean_z"]) for r in rows] != [
                (r["seq"], r["mean_z"]) for r in ordered[0]
            ]:
                raise ValueError("Different reserved lines")
            ordered.append(rows)
    if (
        len(ordered[0]) != 28
        or ordered[0][15]["mean_z"] >= 2900
        or ordered[0][16]["mean_z"] <= 3540
    ):
        raise ValueError("Unexpected split")
    num, den = (
        np.array([[r[k] for r in rows] for rows in ordered]).reshape(2, 2, 28)
        for k in ("n025", "scored")
    )
    return {
        "published_groups": ordered_draws(num, den, [5, 5, 5, 5, 8]),
        "separate_z_ranges": ordered_draws(num, den, [5, 5, 6, 6, 6]),
    }


def head_to_head(records):
    items = [
        sorted(s["fibres"]["per_fibre"], key=lambda r: r["fibre"])
        for name in ("full", "half")
        for s in records[name]
    ]
    identity = [[(r["fibre"], r["n"]) for r in rows] for rows in items]
    if not all(x == identity[0] for x in identity) or len(items[0]) != 22:
        raise ValueError("Unpaired fibres")
    x = np.array([[r["off"] / r["n"] for r in rows] for rows in items]).reshape(2, 2, 22)
    groups = np.split(np.arange(22), 22)
    return paired_rate(x, np.ones_like(x), groups, np.random.default_rng(0), 4000)


def subset(diagnostics, name):
    pairs = [d["fibres"]["arms"][arm][name] for arm in ARMS for d in diagnostics]
    first = [(r["id"], r["n"]) for r in pairs[0]]
    if (
        not first
        or len({k for k, _ in first}) != len(first)
        or not all([(r["id"], r["n"]) for r in rows] == first for rows in pairs)
    ):
        raise ValueError("Subset is not paired")
    n = len(first)

    def counts(col):
        return np.array([[r[col] for r in rows] for rows in pairs]).reshape(3, 2, n)

    den = counts("n")
    bad = counts("off")
    groups = np.split(np.arange(n), n)
    out = {"points": int(den[0, 0].sum()), "fibres": n}
    for i, arm in enumerate(ARMS):
        out[arm] = {
            "off": bad[i].sum(-1).tolist(),
            "hits": counts("hits")[i].sum(-1).tolist(),
            "mean_distance_um": (
                diagnostics[0]["voxel_um"] * counts("distance_sum_L2")[i].sum(-1) / out["points"]
            ).tolist(),
        }
        if i and n > 1:
            out[arm]["pooled_off_change_pp"] = paired_rate(
                bad[[0, i]], den[[0, i]], groups, np.random.default_rng(0), 4000
            )
    return out


def summarise(diagnostics, held, cut):
    result = {}
    for arm in ARMS:
        rows = [
            [row[arm][cut] for row in d["lines"] if not held or row["held"]] for d in diagnostics
        ]
        result[arm] = {k: [sum(r[k] for r in x) for x in rows] for k in ("points", "runs")}
    return result


def check(root, extra):
    def saved(folder, suffix):
        rows = [read(root / folder / f"seed{i}_{suffix}.json") for i in SEEDS]
        for i, r in zip(SEEDS, rows, strict=True):
            validate_score(r, i, suffix)
        return rows

    records = {
        "reference": saved("scores", "reference"),
        "half": saved("half", "refined"),
        "full": saved("scores", "refined"),
    }
    if saved("half", "reference") != records["reference"]:
        raise ValueError("Different controls")
    ds = [read(extra / f"diagnostics{i}.json") for i in SEEDS]
    for i, d, score in zip(SEEDS, ds, records["full"], strict=True):
        if (
            d["seed"] != i
            or d["checkpoint_sha256"] != score["checkpoint_sha256"]
            or d["correction_sha256"] != score["correction_sha256"]
        ):
            raise ValueError("Wrong projection source")
        expected = sorted(
            (r["seq"], r["points"], r["subset"] == "held") for r in score["lines"]["per_line"]
        )
        if sorted((r["seq"], r["points"], r["held"]) for r in d["lines"]) != expected:
            raise ValueError("Mismatched trace populations")
        for arm in ARMS:
            rows = d["fibres"]["arms"][arm]["all"]
            truth = records[arm][i - 1]["fibres"]["per_fibre"]
            if sorted((r["id"], r["n"]) for r in rows) != sorted(
                (r["fibre"], r["n"]) for r in truth
            ):
                raise ValueError("Mismatched fibre populations")
    return {
        "half_minus_full_equal_fibre_off_pp": head_to_head(records),
        "reserved_f025": reserved(records),
        "sustained": {
            k: {
                c: summarise(ds, k == "held", c)
                for c in ("0.5", "1.0", "common_median", "common_integer")
            }
            for k in ("all", "held")
        },
        "held_fibre_subsets": {k: subset(ds, k) for k in ds[0]["fibres"]["arms"]["reference"]},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument(
        "--diagnostics",
        type=Path,
        help="Folder containing diagnostics1.json and diagnostics2.json",
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = check(args.results, args.diagnostics or args.results / "strength")
    if args.out:
        with args.out.open("xb") as f:
            f.write((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf8"))
    elif result != read(args.results / "strength" / "paired.json"):
        raise ValueError("Computed summaries differ from the archive")
    else:
        print(
            "Verified strength comparisons, run counts, held fibre subsets and all 3,125 block draws per partition."
        )
