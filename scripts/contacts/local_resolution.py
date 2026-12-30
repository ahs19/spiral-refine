"""Resample the neighbourhood of every local contact in the original seed 1 atlas.

Selection is conditional on a full-strength coarse contact. Test every compatible
diagonal combination and exclude simple incidence at shared edges or vertices.
Use a rectangular neighbourhood for each pair, including the gap for pairs two
rows apart. Overlapping neighbourhoods are separate tests, not independent sites.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from combined import independent, indices, measure
from run import DEFAULT, SCALE, sha256
from screen import REPLAY, encode, read_report
from subdivide import LEVELS, WIDTH, reference_corners

from spiral_refine.atlas import Band, sample
from spiral_refine.correction import Correction
from spiral_refine.data import Dataset
from spiral_refine.fr20 import FR20
from spiral_refine.strength import half_strength


def selected(report):
    groups = defaultdict(list)
    for i, j in report["triangle_id_pairs"]:
        a, b = i // 4, j // 4
        if abs(a % WIDTH - b % WIDTH) <= 1:
            if a == b:
                raise ValueError("Same-cell case requires another test")
            groups[a, b].append((i, j))
    return dict(sorted(groups.items()))


def layout(a, b):
    r, c = divmod(a, WIDTH)
    s, d = divmod(b, WIDTH)
    return (min(r, s), min(c, d), abs(r - s) + 1, abs(c - d) + 1)


def corners(grid, cell, rect):
    r, c = divmod(cell, WIDTH)
    u, v = r - rect[0], c - rect[1]
    return grid[u : u + 2, v : v + 2]


def verify_archived(groups, saved):
    """Check every compatible pair across the two archived cells with Python integers."""
    n = incident = 0
    for (a, b), expected in groups.items():
        rect = layout(a, b)
        q = np.full((rect[2] + 1, rect[3] + 1, 3), -1, np.int32)
        for key in (a, b):
            part = corners(q, key, rect)
            used = part[..., 0] >= 0
            if not np.array_equal(part[used], saved[key][used]):
                raise ValueError("Inconsistent archived corners")
            part[:] = saved[key]
        actual = []
        for i in range(4 * a, 4 * a + 4):
            for j in range(4 * b, 4 * b + 4):
                x, y = ([[r - rect[0], c - rect[1]] for r, c in indices(k, WIDTH)] for k in (i, j))
                x, y = list(map(tuple, x)), list(map(tuple, y))
                if independent(x, y, q):
                    actual.append((i, j))
                    incident += bool(set(x) & set(y))
        if sorted(expected) != sorted(actual):
            raise ValueError(f"Archived contact disagreement at cells {a}, {b}")
        n += len(actual)
    return {"triangle_pairs": n, "beyond_incidence": incident, "nonincident": n - incident}


def integer_patch(x):
    scaled = x.astype(np.float64) * (4 * SCALE)
    if not np.isfinite(scaled).all() or scaled.min() < 0 or scaled.max() >= 2**30:
        raise ValueError("Out-of-range coordinates")
    y = scaled.astype(np.int32)
    if not np.array_equal(y, scaled):
        raise ValueError("Inexact coordinate encoding")
    return y


def pack(patches):
    """Rigid integer translations separate x boxes. Blank rows prevent connecting faces."""
    height = max(len(p) for p in patches) + 1
    width = max(p.shape[1] for p in patches)
    grid = np.full((height * len(patches), width, 3), -1, np.int32)
    start = 0
    for i, patch in enumerate(patches):
        x = patch[..., 0]
        lo, hi = int(x.min()), int(x.max())
        if start + hi - lo >= 2**30:
            raise ValueError("Packed coordinates exceed the predicate bound")
        out = grid[i * height : i * height + len(patch), : patch.shape[1]]
        out[:] = patch
        out[..., 0] = x - lo + start
        if not np.array_equal(out[..., 0] + lo - start, x):
            raise ValueError("Inexact translation")
        start += hi - lo + 1
    return grid, height


def assess(exe, folder, ordered, patches, n):
    stride = LEVELS[-1] // n
    subset = [p[::stride, ::stride] for p in patches]
    grid, height = pack(subset)
    stats = measure(exe, grid, 256 * SCALE, folder)
    if stats["quads"] != sum((len(p) - 1) * (p.shape[1] - 1) for p in subset):
        raise ValueError("Unexpected support in the packed grid")
    across = defaultdict(list)
    anywhere = set()
    for i, j in stats["triangle_id_pairs"]:

        def locate(k):
            row, col = divmod(k // 4, grid.shape[1])
            index, u = divmod(row, height)
            r, c, _, _ = layout(*ordered[index])
            return index, (r + u // n) * WIDTH + c + col // n, [u, col, k % 4]

        a, s, x = locate(i)
        b, t, y = locate(j)
        if a != b:
            raise ValueError("Unexpected contact across disjoint test rectangles")
        anywhere.add(a)
        if tuple(sorted((s, t))) == ordered[a]:
            across[a].append([x, y])
    return {
        "subdivisions": n,
        "step_L2": 8 / n,
        "original_cell_pairs_contacting": len(across),
        "rectangles_with_any_contact": len(anywhere),
        "rectangles": sorted(anywhere),
        "triangle_pairs_across_original_cells": sum(map(len, across.values())),
        "contacts_by_pair": [
            {"pair": i, "count": len(v), "first": v[0]} for i, v in sorted(across.items())
        ],
    }


def check(a):
    groups = selected(read_report(REPLAY))
    ordered = list(groups)
    keys = sorted({k for pair in ordered for k in pair})
    saved = reference_corners(a.original, keys)
    archived = verify_archived(groups, saved)
    data = Dataset(a.data)
    model = FR20(data.checkpoint(1), data.file("axis"))
    band = Band()
    z, t = band.coordinates(model.dr)
    units = np.pi * model.dr / band.step
    outer = int(np.floor(units * band.outer**2))
    fine = LEVELS[-1]
    raw = []
    for key in ordered:
        r, c, h, w = layout(*key)
        zz = (z[r] + band.step * np.arange(h * fine + 1) / fine).astype(np.float32)
        tt = np.sqrt((outer - c - np.arange(w * fine + 1) / fine) / units)
        if not np.array_equal(zz[::fine], z[r : r + h + 1]) or not np.array_equal(
            tt[::fine], t[c : c + w + 1]
        ):
            raise ValueError("Coarse parameters do not nest")
        raw.append(sample(model, zz, tt))
    checkpoint = model.sha256
    del model
    result = {
        "scan": "PHerc0332 20251211183505",
        "seed": 1,
        "selected_atlas_sha256": sha256(a.original),
        "checkpoint_sha256": checkpoint,
        "correction_sha256": sha256(a.correction),
        "selection": "absolute column difference <= 1, before contact masking",
        "archived": archived,
        "cells": len(keys),
        "pairs": len(ordered),
        "parent_cells": [[divmod(i, WIDTH), divmod(j, WIDTH)] for i, j in ordered],
    }
    for arm in ("reference", "full", "half"):
        if arm == "reference":
            grids = list(map(integer_patch, raw))
        else:
            field = Correction.load(a.correction).require_full()
            if field.source_sha256 != checkpoint:
                raise ValueError("Mismatched seed")
            if arm == "half":
                field = half_strength(field)
            grids = [integer_patch(field.apply(p, inverse=True)) for p in raw]
            del field
        if arm == "full":
            diff = []
            for key, g in zip(ordered, grids, strict=True):
                for k in key:
                    d = corners(g[::fine, ::fine], k, layout(*key)) - saved[k]
                    diff.extend(np.max(np.abs(d), axis=-1).ravel())
            result["corner_check"] = {
                "occurrences": len(diff),
                "exact": int(np.sum(np.array(diff) == 0)),
                "max_abs_L2": float(max(diff)) / (4 * SCALE),
            }
        result[arm] = [assess(a.exe, a.out.parent, ordered, grids, n) for n in LEVELS]
        print(
            arm,
            [
                (x["original_cell_pairs_contacting"], x["rectangles_with_any_contact"])
                for x in result[arm]
            ],
            flush=True,
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--correction", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=DEFAULT)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    payload = check(args)
    with args.out.open("xb") as fp:
        fp.write(encode(payload))
