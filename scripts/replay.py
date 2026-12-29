"""Reconstruct effect estimates from bundled counts with the standard library.

No external code, downloads, installation or checkpoint required. This validates
aggregation, pairing and provenance. Use the reproduction guide for raw scoring.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pooled(rows, num, den):
    return sum(x[num] for x in rows) / sum(x[den] for x in rows)


def arm(r):
    lines = r["lines"]["per_line"]
    fib = r["fibres"]["per_fibre"]
    patch = r["patches"]["per_patch"]
    held = [s for s in lines if s["subset"] == "held"]
    require((len(lines), len(held), len(fib), len(patch)) == (51, 28, 22, 597), "Wrong cohort")
    require(sum(p["quads"] for p in patch) == 418437, "Wrong patch area")
    require(sum(t["points"] for t in lines) == 152139, "Wrong line denominator")
    require(sum(t["n"] for t in fib) == 3522, "Wrong fibre denominator")
    for t in lines:
        require(0 <= t["n025"] <= t["n05"] <= t["scored"] <= t["points"], "Invalid line counts")
    for t in fib:
        require(0 <= t["off"] <= t["n"], "Invalid absolute counts")
    for t in patch:
        require(0 <= t["satisfied"] <= t["quads"], "Invalid patch counts")
    metrics = {
        "f025": pooled(lines, "n025", "scored"),
        "f025_cens": pooled(lines, "n025", "points"),
        "f05": pooled(lines, "n05", "scored"),
        "held": pooled(held, "n025", "scored"),
        "held_patches": pooled(patch, "satisfied", "quads"),
        "held_off": mean(t["off"] / t["n"] for t in fib),
        "held_correct": 1 - pooled(fib, "off", "n"),
    }
    return metrics, sum(t["jumps"] for t in lines), sum(t["points"] - t["scored"] for t in lines)


def pairs(r):
    result = []
    for rows, id_key, count in [
        (r["lines"]["per_line"], "seq", "points"),
        (r["fibres"]["per_fibre"], "fibre", "n"),
        (r["patches"]["per_patch"], "name", "quads"),
    ]:
        require(len({r[id_key] for r in rows}) == len(rows), "Duplicate identity")
        result.append(sorted((r[id_key], r[count], r.get("subset")) for r in rows))
    return result


def replay(folder):
    saved = read(folder / "compared.json")
    changes = []
    print(folder.name)
    ids = None
    for i in (1, 2):
        base, new = [read(folder / f"seed{i}_{tag}.json") for tag in ("reference", "refined")]
        require(
            base["seed"] == new["seed"] == i
            and base["arm"] == "reference"
            and new["arm"] == "refined",
            "Wrong arm",
        )
        require(base["checkpoint_sha256"] == new["checkpoint_sha256"], "Wrong checkpoint")
        require(
            base["correction_sha256"] is None and len(new["correction_sha256"]) == 64,
            "Wrong correction",
        )
        if ids is None:
            ids = pairs(base)
        require(ids == pairs(base) == pairs(new), "Unpaired observations")
        a, j, k = arm(base)
        b, l, m = arm(new)
        print(f"  seed {i}  jumps {j} -> {l}   off-model {k} -> {m}")
        changes.append({key: 100 * (b[key] - a[key]) for key in a})
    for key in changes[0]:
        row = saved[key]["f025"] if key == "held" else saved[key]
        vals = [r[key] for r in changes]
        for x, y in zip(vals, row["per_seed"], strict=True):
            require(math.isclose(x, y, abs_tol=1e-9), key)
        x = mean(vals)
        require(math.isclose(x, row["mean"], abs_tol=1e-9), key)
        print(f"  {key:16}  {x:+8.4f} pp")
    print("  Saved decision", saved["protocol"]["verdict"])
    return changes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "folders",
        nargs="*",
        type=Path,
        default=[Path("results") / n for n in ("scores", "half", "villa", "windows")],
    )
    for path in p.parse_args().folders:
        replay(path)
    print(
        "Every reconstructed effect matched. Use scripts/intervals.py for intervals and "
        "scripts/check_protocol.py for upstream decisions."
    )
