"""Paired whole-unit comparisons, following the published PHerc0332 promote.py.

Report percentage-point changes, retaining seed pairing within the same
spatial resample. These are comparisons of geometry. There is no prize
threshold associated with this test.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .data import Dataset
from .fr20 import CHECKPOINTS
from .metrics import DEVELOPMENT_Z

# Frozen identities and sample sizes, independent of model predictions. Derived
# from scores_trim.json (either seed) and the trace split in docs/protocol.md.
# Each line is ID, total samples and, for traces only, subset. Join fields by
# tab and sorted rows by LF, without a trailing newline. Patch sizes are
# frozen_area / 400. Fibre sizes are the original held record counts.
_COHORT = {
    "lines": "bbea21fb13a6d37470b8ead98932e0164ae5c76b5856d7c2904690d4a238f2e2",
    "fibres": "37a75cb84e376c53c4c75661ba2d4b79f50acd89269dfbf33e6ec0e60223d126",
    "patches": "530e981f5197c8c2e41bd4d307ad567b62ebf3e4461b5abed23a75348ac68e1f",
}


def validate_score(score, seed, arm):
    """Reject incomplete or substituted populations before making a decision."""
    if (
        score["seed"] != seed
        or score["arm"] != arm
        or score["checkpoint_sha256"] != CHECKPOINTS[seed]
    ):
        raise ValueError("Mismatched FR20 checkpoint, seed or comparison arm")
    correction = score["correction_sha256"]
    if arm == "reference":
        if correction is not None:
            raise ValueError("The reference must have no correction")
    elif not isinstance(correction, str) or not re.fullmatch("[0-9a-f]{64}", correction):
        raise ValueError("Missing or malformed correction digest")

    for group, key, identity, counts in [
        ("lines", "per_line", "seq", ("points", "scored", "n025", "n05", "jumps")),
        ("patches", "per_patch", "name", ("quads", "satisfied")),
        ("fibres", "per_fibre", "fibre", ("n", "off")),
    ]:
        rows = []
        for item in score[group][key]:
            numbers = [item[k] for k in counts]
            if any(type(x) is not int or x < 0 for x in numbers) or numbers[0] <= 0:
                raise ValueError(f"Invalid counts for {group}")
            name = item[identity]
            if not isinstance(name, str) or any(c in name for c in "\t\r\n"):
                raise ValueError(f"Invalid identity for {group}")
            record = f"{name}\t{numbers[0]}"
            if group == "lines":
                total, scored, q, h, jumps = numbers
                if not (q <= h <= scored <= total and jumps < scored):
                    raise ValueError("Invalid trace counts")
                z = item["mean_z"]
                if type(z) not in (float, int) or not np.isfinite(z):
                    raise ValueError("Invalid trace height")
                subset = "development" if DEVELOPMENT_Z[0] <= z <= DEVELOPMENT_Z[1] else "held"
                if item["subset"] != subset:
                    raise ValueError("Line subset disagrees with its mean height")
                record += f"\t{subset}"
            elif numbers[1] > numbers[0]:
                raise ValueError(f"Count exceeds population for {group}")
            rows.append(record)
        if hashlib.sha256("\n".join(sorted(rows)).encode("utf8")).hexdigest() != _COHORT[group]:
            raise ValueError(f"Expected the complete frozen cohort for {group}")


def blocks(n, count):
    """Last line block absorbs the remainder, as in the public test."""
    if n < count:
        raise ValueError("Fewer lines than blocks.")
    size = n // count
    return np.split(np.arange(n), size * np.arange(1, count))


def paired_rate(num, den, groups, rng, n):
    """For counts [arm, seed, unit], return candidate minus reference in points."""
    num = np.asarray(num, float)
    den = np.asarray(den, float)
    if num.shape != den.shape or num.ndim != 3 or num.shape[0] != 2 or np.any(den <= 0):
        raise ValueError("Wrong score array shape or invalid denominator.")
    if not np.array_equal(np.sort(np.concatenate(groups)), np.arange(num.shape[2])):
        raise ValueError("Groups must partition the observations")

    def grouped(x):
        return np.stack([x[..., g].sum(axis=-1) for g in groups], axis=-1)

    a, b = grouped(num), grouped(den)

    def delta(aa, bb):
        p = aa / bb
        return 100 * (p[1] - p[0])

    draws = rng.integers(0, len(groups), size=(n, len(groups)))

    def sample(x):
        return x[:, :, draws].sum(axis=-1)

    per_seed = delta(a.sum(axis=-1), b.sum(axis=-1))
    changes = delta(sample(a), sample(b)).mean(axis=0)
    leave_out = delta(a.sum(axis=-1, keepdims=True) - a, b.sum(axis=-1, keepdims=True) - b).mean(
        axis=0
    )
    return {
        "per_seed": per_seed.tolist(),
        "mean": float(per_seed.mean()),
        "ci90": np.percentile(changes, [5, 95]).tolist(),
        "leave_one_group_out": [float(leave_out.min()), float(leave_out.max())],
    }


def classify(lines, off, patches):
    """The two published criteria, including the spatial stability check."""

    def sign(ci):
        return 1 if ci[0] > 0 else -1 if ci[1] < 0 else 0

    stable = sign(lines["ci90"]) == sign(lines["ci90_5blocks"]) != 0
    geometry = min(lines["per_seed"]) >= 1.0 and lines["ci90"][0] > 0 and off["ci90"][1] < 1.0
    topology = max(off["per_seed"]) <= -2.0 and off["ci90"][1] < 0 and lines["ci90"][0] > -0.5
    patches_ok = patches["mean"] > -2.0 and patches["ci90"][0] > -2.0
    verdict = "NOT PROMOTED"
    if geometry or topology:
        if stable and patches_ok:
            verdict = "PROMOTE (geometry route)" if geometry else "PROMOTE (topology route)"
        else:
            verdict = "INCONCLUSIVE (spatially unstable or patch guard)"
    return {
        "stable": stable,
        "geometry": geometry,
        "topology": topology,
        "patches_ok": patches_ok,
        "verdict": verdict,
    }


def compare(data: Dataset, folder, n=4000):
    """Read saved reports. No reference checkpoint or scan required."""
    folder = Path(folder)
    data.verify(["patch-metadata"])
    scores = [
        [json.loads((folder / f"seed{j}_{name}.json").read_text()) for j in (1, 2)]
        for name in ("reference", "refined")
    ]
    for i, row in enumerate(scores):
        for j, r in enumerate(row):
            validate_score(r, j + 1, ("reference", "refined")[i])

    def arrays(section, rows, key, cols, sorter, select=lambda row: True):
        stores = []
        ids = None
        for arms in scores:
            pair = []
            for sc in arms:
                points = sorted((p for p in sc[section][rows] if select(p)), key=sorter)
                population = [p[key] for p in points]
                if ids is not None and ids != population:
                    raise ValueError(f"Unpaired records {section}")
                ids = population
                pair.append([[p[c] for p in points] for c in cols])
            stores.append(pair)
        mat = np.asarray(stores, float).transpose(2, 0, 1, 3)
        if not np.all(mat[0] == mat[0, 0, 0]):
            raise ValueError(f"Inconsistent populations {section}")
        return ids, mat

    out = {"resamples": n, "units": "percentage points, refined minus reference"}

    def line_data(selection):
        return arrays(
            "lines",
            "per_line",
            "seq",
            ["points", "scored", "n025", "n05", "jumps"],
            lambda r: r["mean_z"],
            selection,
        )

    ids, (total, scored, q, h, jumps) = line_data(lambda _: True)
    if len(ids) != 51:
        raise ValueError("Expected 51 lines")
    for key, num, den in [
        ("f025", q, scored),
        ("f025_cens", q, total),
        ("f05", h, scored),
        ("f05_cens", h, total),
    ]:
        report = paired_rate(num, den, blocks(51, 10), np.random.default_rng(0), n)
        # The published pseudorandom sequence continues after the five-block draw.
        rng = np.random.default_rng(0)
        report["ci90_5blocks"] = paired_rate(num, den, blocks(51, 5), rng, n)["ci90"]
        out[key] = report
    fib, (nf, bad) = arrays("fibres", "per_fibre", "fibre", ["n", "off"], lambda r: r["fibre"])
    groups = np.split(np.arange(len(fib)), len(fib))
    out["held_off"] = paired_rate(bad / nf, np.ones_like(nf), groups, rng, n)
    patches, (nq, sat) = arrays(
        "patches", "per_patch", "name", ["quads", "satisfied"], lambda r: r["name"]
    )

    def zpos(key):
        box = json.loads((data.patch_dir(key) / "meta.json").read_text())["bbox"]
        return 0.5 * (box[0][2] + box[1][2])

    pg = np.array_split(np.argsort([zpos(k) for k in patches]), 10)
    out["held_patches"] = paired_rate(sat, nq, pg, rng, n)
    out["protocol"] = classify(out["f025"], out["held_off"], out["held_patches"])
    out["held_correct"] = paired_rate(nf - bad, nf, groups, np.random.default_rng(0), n)
    out["jumps_per_1k"] = {
        k: (np.asarray(v) * 10).tolist()
        for k, v in paired_rate(jumps, scored, blocks(51, 10), np.random.default_rng(0), n).items()
    }
    # This is an additional transfer test, outside the project's definition.
    for label in ("held", "development"):
        ids, (total, scored, q, h, jumps) = line_data(lambda r, label=label: r["subset"] == label)
        group = blocks(len(ids), 5)
        out[label] = {
            k: paired_rate(c, scored, group, np.random.default_rng(0), n)
            for k, c in [("f025", q), ("f05", h)]
        }
        out[label]["improved_lines"] = np.sum(q[1] / scored[1] > q[0] / scored[0], axis=1).tolist()
    return out
