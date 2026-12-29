"""Exhaustively test all compatible triangles of small folded grids."""

from __future__ import annotations

import argparse
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
from combined import independent, indices, measure
from run import DEFAULT
from validate import normal


def complete(grid):
    nr, nc, _ = grid.shape
    triangles = {}
    for r in range(nr - 1):
        for c in range(nc - 1):
            if np.any(grid[r : r + 2, c : c + 2] < 0):
                continue
            corners = [(r, c), (r, c + 1), (r + 1, c + 1), (r + 1, c)]
            for side, omit in enumerate((2, 0, 3, 1)):
                k = 4 * (r * nc + c) + side
                tri = [v for j, v in enumerate(corners) if j != omit]
                if set(tri) != set(indices(k, nc)):
                    raise ValueError("Inconsistent face convention")
                if not any(normal([tuple(map(int, grid[i])) for i in tri])):
                    raise ValueError("Degenerate triangle in test fixture")
                triangles[k] = tri
    pairs = []
    incident = 0
    for (i, a), (j, b) in itertools.combinations(triangles.items(), 2):
        if i // 4 == j // 4 and i // 2 != j // 2:
            continue
        incident += bool(set(a) & set(b))
        if independent(a, b, grid):
            pairs.append((i, j))
    return pairs, incident


def check(exe):
    rng = np.random.default_rng(10021)
    cases = [rng.integers(0, 65, (4, 5, 3), dtype=np.int32) for _ in range(12)]
    cases[0][1, 3] = -1
    cases[1][1, 2:4] = -1
    u, v = np.indices((4, 6))
    # Folded coplanar facets, nonplanar hinges, separated parallel sheets
    # and a regular grid. The projected edge and the common face touch z=8.
    for z in (np.zeros_like(v), (v >= 3) * (v - 2), np.maximum(v - 4, 0)):
        cases.append(np.stack((4 * u, 4 * np.abs(v - 2), 8 + z), axis=-1))
    cases.append(np.stack((3 * u, v, np.full_like(u, 8)), axis=-1))
    # Coplanar nonlocal polygon overlap, large but exactly representable integers.
    x = np.array([[0, 2, 4, 6], [1, 3, 5, 7], [3, 5, 7, 9]])
    y = np.array([[1, 1, 1, 1], [4, 4, 4, 4], [2, 2, 2, 2]])
    cases.append(np.stack((x, y, 2 * x + 3 * y), axis=-1))
    cases.append(cases[2].astype(np.int64) * 15000000)
    total = separate = extended = runs = 0
    with tempfile.TemporaryDirectory() as td:
        for case in cases:
            g = case.astype(np.int32)
            ref, incident = complete(g)
            for span in (1, 8, 123) if g.max() <= 1000 else (17000000, 250000000):
                box = measure(exe, g, span, Path(td))
                if box["triangle_id_pairs"] != ref or incident != box["incident_pairs"]:
                    raise ValueError("Exact check or pruning disagrees with all-pairs enumeration")
                runs += 1
            total += len(ref)
            separate += box["nonincident_contacts"]
            extended += box["beyond_incidence"]
    return {
        "grids": len(cases),
        "tree_runs": runs,
        "defects": total,
        "nonincident": separate,
        "beyond_incidence": extended,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=DEFAULT)
    print(json.dumps(check(p.parse_args().exe.resolve()), indent=2))
