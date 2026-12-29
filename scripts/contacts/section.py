"""Cut a reproducibly chosen pair of triangles by a plane for display.

The original contact lists use exact integers. Only the illustration uses
floating point line intersections on this small subset of triangles.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from combined import indices
from run import SCALE
from screen import REPLAY, encode, make_mask, read_archive

N = 23901


def unit(v):
    return v / np.linalg.norm(v)


def normal(t):
    return unit(np.cross(t[1] - t[0], t[2] - t[0]))


def cut(t, centre, axis):
    """Return endpoints of an ordinary transverse section through a triangle."""
    h = (t - centre) @ axis
    if h.min() > 0 or h.max() < 0:
        return None
    points = list(t[h == 0])
    for k in range(3):
        if h[k] * h[k - 1] < 0:
            points.append(t[k] + (t[k - 1] - t[k]) * h[k] / (h[k] - h[k - 1]))
    if len(points) != 2:
        return None
    return np.asarray(points)


def intersection(a, b):
    na, nb = normal(a), normal(b)
    axis = np.cross(na, nb)
    if np.linalg.norm(axis) < 1e-12:
        return None
    axis = unit(axis)
    ac, bc = cut(a, b[0], nb), cut(b, a[0], na)
    if ac is None or bc is None:
        return None
    low = max(min(ac @ axis), min(bc @ axis))
    high = min(max(ac @ axis), max(bc @ axis))
    if high <= low:
        return None
    centre = ac[0] + axis * ((low + high) / 2 - ac[0] @ axis)
    x = unit(np.cross(na, axis))
    y = unit(np.cross(axis, x))
    return high - low, centre, axis, np.stack([x, y], axis=1)


def triangle(code, grid):
    return np.array([grid[p] for p in indices(code, N)], float) / (4 * SCALE)


def section(path):
    info, grid = read_archive(path)
    findings = json.loads(REPLAY.read_text())
    keep, mask = make_mask(grid, findings)
    candidates = []
    for i, j in findings["triangle_id_pairs"]:
        if (i // 2) % 2 or (j // 2) % 2 or abs((i // 4) % N - (j // 4) % N) <= 64:
            continue
        result = intersection(triangle(i, grid), triangle(j, grid))
        if result is not None:
            candidates.append((result[0], i, j, result))
    length, i, j, (_, origin, axis, basis) = max(candidates, key=lambda item: item[:3])
    turns2 = np.linspace(info["nominal_first_turn"] ** 2, info["nominal_last_turn"] ** 2, N)
    traces = []
    half_width = 12
    for code in sorted([i, j], key=lambda x: (x // 4) % N):
        r, c = divmod(code // 4, N)
        traces.append(
            {
                "triangle_id": code,
                "cell": [r, c],
                "turn_centre": float(np.sqrt(turns2[c : c + 2].mean())),
                "segments": [],
            }
        )
        for row in range(max(0, r - half_width), min(grid.shape[0] - 1, r + half_width + 1)):
            for col in range(max(0, c - half_width), min(N - 1, c + half_width + 1)):
                if np.any(grid[row : row + 2, col : col + 2, 0] < 0):
                    continue
                retained = bool(np.all(keep[row : row + 2, col : col + 2]))
                for h in (0, 1):
                    k = 4 * (N * row + col) + h
                    v = cut(triangle(k, grid), origin, axis)
                    if v is not None:
                        xy = (v - origin) @ basis
                        traces[-1]["segments"].append([k, retained, xy.tolist()])
        if not any(k == code and not retained for k, retained, _ in traces[-1]["segments"]):
            raise ValueError("Displayed pair is absent or unexpectedly retained")
    return {
        "selection": "Longest transverse intersection among split 0 pairs over 64 columns apart.",
        "candidates": len(candidates),
        "archive_sha256": findings["archive_sha256"],
        "contact_mask": mask,
        "length_L2": float(length),
        "centre_xyz_L2": origin.tolist(),
        "plane_normal_xyz": axis.tolist(),
        "in_plane_axes_xyz": basis.T.tolist(),
        "radius_cells": half_width,
        "traces": traces,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = section(a.original)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        f.write(encode(result))
    print(result["candidates"], result["length_L2"], [t["cell"] for t in result["traces"]])
