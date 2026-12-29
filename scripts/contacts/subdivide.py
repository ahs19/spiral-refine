"""Check mesh resolution at the original distant contacts.

These pairs are selected on a failure of the refined grid. They are
unsuitable for ranking models or estimating a global rate of contact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from run import SCALE, sha256
from screen import REPLAY, encode, read_archive
from validate import oracle

from spiral_refine.atlas import Band, sample
from spiral_refine.correction import Correction, Refined
from spiral_refine.data import Dataset
from spiral_refine.fr20 import FR20

WIDTH = 23901
LEVELS = (1, 2, 4, 8, 16)


def selected(report):
    ids = [
        (a // 4, b // 4)
        for a, b in report["triangle_id_pairs"]
        if abs((a // 4) % WIDTH - (b // 4) % WIDTH) > 64
    ]
    return len(ids), sorted(set(ids))


def reference_corners(archive, ids):
    _, mesh = read_archive(archive)
    out = {}
    for i in ids:
        r, c = divmod(i, WIDTH)
        q = mesh[r : r + 2, c : c + 2]
        if np.any(q < 0):
            raise ValueError("Missing archived corner")
        out[i] = q.copy()
    return out


def triangles(x):
    """Make all four triplets per cell. Coordinates must be exactly representable."""
    s = x.astype(np.float64) * (4 * SCALE)
    if not np.isfinite(s).all() or s.min() < 0 or s.max() >= 2**30:
        raise ValueError("Coordinate outside the exact test range")
    y = s.astype(np.int64)
    if not np.array_equal(y, s):
        raise ValueError("Inexact coordinate conversion")
    a, b, c, d = (y[:-1, :-1], y[:-1, 1:], y[1:, :-1], y[1:, 1:])
    q = np.stack([a, b, c, d], axis=2).reshape(-1, 4, 3)
    t = q[:, [(0, 1, 2), (3, 2, 1), (1, 3, 0), (2, 0, 3)], :].reshape(-1, 3, 3)
    normals = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    if np.any((normals == 0).all(axis=1)):
        raise ValueError("Zero-area triangle in subgrid")
    return t, t.min(axis=1), t.max(axis=1)


def first_hit(one, two):
    """Closed bounding boxes, then exact segment/triangle intersections."""
    a, amin, amax = one
    b, bmin, bmax = two
    for start in range(0, len(a), 64):
        stop = start + 64
        hit = np.ones((len(a[start:stop]), len(b)), dtype=bool)
        for k in range(3):
            hit &= amax[start:stop, k, None] >= bmin[:, k]
            hit &= amin[start:stop, k, None] <= bmax[:, k]
        for x, y in zip(*np.nonzero(hit), strict=True):
            i, j = int(x) + start, int(y)
            if oracle(a[i].tolist(), b[j].tolist()):
                return [i, j]
    return None


def assess(patches, pairs):
    result = {}
    for n in LEVELS:
        stride = LEVELS[-1] // n
        tris = {k: triangles(v[::stride, ::stride]) for k, v in patches.items()}
        witnesses = []
        for m, (a, b) in enumerate(pairs):
            witness = first_hit(tris[a], tris[b])
            if witness is not None:
                witnesses.append([m, *witness])
        result[str(n)] = {"pairs": len(witnesses), "witnesses": witnesses}
    return result


def check(a):
    report = json.loads(REPLAY.read_bytes())
    count, pairs = selected(report)
    ids = sorted({k for pair in pairs for k in pair})
    saved = reference_corners(a.original, ids)
    d = Dataset(a.data)
    base = FR20(d.checkpoint(1), d.file("axis"))
    refined = Refined(base, Correction.load(a.correction))
    band = Band()
    z, t = band.coordinates(base.dr)
    units = np.pi * base.dr / band.step
    out = int(np.floor(units * band.outer**2))
    g = np.linspace(0, 1, LEVELS[-1] + 1)
    raw, warped = {}, {}
    differences = []
    for k in ids:
        r, c = divmod(k, WIDTH)
        zz = (z[r] + band.step * g).astype(np.float32)
        tt = np.sqrt((out - c - g) / units)
        if not np.array_equal(tt[:: LEVELS[-1]], t[c : c + 2]):
            raise ValueError("Corner parameter mismatch")
        raw[k] = sample(base, zz, tt)
        warped[k] = refined.correction.apply(raw[k], inverse=True)
        corners = warped[k][:: LEVELS[-1], :: LEVELS[-1]]
        differences.append(np.max(np.abs(corners - saved[k] / (4 * SCALE)), axis=-1))
    diff = np.stack(differences)
    print(f"Checking {len(pairs)} pairs across {len(ids)} cells", flush=True)
    return {
        "input_atlas_sha256": sha256(a.original),
        "checkpoint_sha256": base.sha256,
        "correction_sha256": sha256(a.correction),
        "selected_triangle_pairs": count,
        "cells": len(ids),
        "pairs": len(pairs),
        "cell_pairs": [[divmod(x, WIDTH), divmod(y, WIDTH)] for x, y in pairs],
        "corner_occurrences": int(diff.size),
        "exact_corners": int((diff == 0).sum()),
        "worst_corner_error_L2": float(diff.max()),
        "reference": assess(raw, pairs),
        "refined": assess(warped, pairs),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--correction", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("data"))
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    data = check(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as fp:
        fp.write(encode(data))
    for key in ("reference", "refined"):
        print(key, [d["pairs"] for d in data[key].values()])
