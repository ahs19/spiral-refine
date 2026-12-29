"""Independent exact checks of the contact predicate and its spatial pruning."""

from __future__ import annotations

import argparse
import itertools
import json
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from run import DEFAULT, face, invoke


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y * w - z * v, z * u - x * w, x * v - y * u)


def normal(t):
    return cross(sub(t[1], t[0]), sub(t[2], t[0]))


def edges(t):
    return zip(t, (t[1], t[2], t[0]))


# Independent segment clipping in the plane of a triangle. All integers,
# including rational numerators and denominators, are Python arbitrary precision.
def segment(p, q, triangle, n):
    a = dot(n, sub(p, triangle[0]))
    b = dot(n, sub(q, triangle[0]))
    if a * b > 0:
        return False

    def tests(point):
        return [dot(n, cross(sub(y, x), sub(point, x))) for x, y in edges(triangle)]

    left, right = tests(p), tests(q)
    if a != b:
        # The plane intersection is (a*q - b*p)/(a-b).
        return all((a * r - b * l) * (a - b) >= 0 for l, r in zip(left, right))

    # Both endpoints lie on the plane. Clip the segment parameter in [0,1]
    # by each linear constraint (1-t)*left + t*right >= 0.
    lo, hi = (0, 1), (1, 1)
    for l, r in zip(left, right):
        if l < 0 and r < 0:
            return False
        if l < 0 and (-l) * lo[1] > lo[0] * (r - l):
            lo = -l, r - l
        if r < 0 and l * hi[1] < hi[0] * (l - r):
            hi = l, l - r
    return lo[0] * hi[1] <= hi[0] * lo[1]


def oracle(a, b):
    for tri, other in ((a, b), (b, a)):
        n = normal(tri)
        if not any(n):
            raise ValueError("Zero-area triangle in independent test")
        if any(segment(p, q, tri, n) for p, q in edges(other)):
            return True
    return False


def case_pairs():
    base = ((0, 0, 0), (12, 0, 0), (0, 12, 0))
    cases = [
        (((1, 1, 0), (2, 1, 0), (1, 2, 0)), True),
        (((9, 9, 0), (12, 10, 0), (11, 11, 0)), False),
        (((12, 0, 0), (17, 0, 2), (13, 4, 1)), True),
        (((1, 2, -1), (1, 2, 2), (2, 2, 2)), True),
        (((1, 2, 1), (3, 2, 1), (2, 3, 1)), False),
        (((0, 12, 0), (12, 0, 0), (10, 9, 0)), True),
        (((5, 7, 0), (12, 9, 0), (9, 12, 0)), True),
        (((5, 8, 0), (12, 9, 0), (9, 12, 0)), False),
        (((0, 3, 0), (0, 6, 0), (-8, 7, 0)), True),
        (base[::-1], True),
    ]
    result = []
    for tri, hit in cases:
        if oracle(base, tri) != hit:
            raise ValueError("Incorrect oracle result on known example")
        for p in itertools.permutations(tri):
            result.extend([(base, p), (p, base)])
    rng = random.Random(25017)
    for mode in ("general", "xy", "yz", "zx", "oblique", "vertex", "large", "thin"):
        count = 0
        while count < 500:

            def point(mode=mode):
                bound = 2**29 - 1 if mode == "large" else 7
                x, y, z = (rng.randint(-bound, bound) for _ in range(3))
                return {
                    "xy": (x, y, 2),
                    "yz": (-4, y, z),
                    "zx": (x, 0, z),
                    "oblique": (x, y, 3 * x - 2 * y + 1),
                    "thin": (x * 60000000, y * 60000000, z),
                }.get(mode, (x, y, z))

            a, b = (tuple(point() for _ in range(3)) for _ in range(2))
            if mode == "vertex":
                b = (a[2], b[1], b[2])
            if any(normal(a)) and any(normal(b)):
                result.append((a, b))
                count += 1
    return result


def test_pairs(exe):
    cases = case_pairs()
    text = "".join(" ".join(str(x) for point in a + b for x in point) + "\n" for a, b in cases)
    job = subprocess.run(
        [str(exe), "--pairs"], input=text, text=True, capture_output=True, check=True
    )
    got = list(map(int, job.stdout.split()))
    ref = [int(oracle(a, b)) for a, b in cases]
    if got != ref:
        raise ValueError("Exact contact predicates disagree")
    return {"pairs": len(ref), "contacts": sum(ref), "disjoint": len(ref) - sum(ref)}


def brute(grid, alt):
    height, width, _ = grid.shape
    faces = {}
    for r in range(height - 1):
        for c in range(width - 1):
            if np.any(grid[r : r + 2, c : c + 2] < 0):
                continue
            a = (r, c)
            b = (r, c + 1)
            d = (r + 1, c + 1)
            e = (r + 1, c)
            triangles = ((a, b, d), (a, d, e)) if alt else ((a, b, e), (e, b, d))
            for i, v in enumerate(triangles):
                key = 2 * (r * width + c) + i
                if set(v) != set(face(key, width, alt)):
                    raise ValueError("Different diagonal in index decoder")
                coords = tuple(tuple(map(int, grid[x])) for x in v)
                if not any(normal(coords)):
                    return None
                faces[key] = (set(v), coords)

    hits, box_count, incident = [], 0, 0
    for (i, (a, pa)), (j, (b, pb)) in itertools.combinations(faces.items(), 2):
        box = all(max(u) >= min(v) and max(v) >= min(u) for u, v in zip(zip(*pa), zip(*pb)))
        box_count += box
        if a & b:
            incident += 1
            continue
        # Deliberately do not prune, even if the boxes are disjoint.
        if oracle(pa, pb):
            hits.append((i, j))
    return len(faces), box_count, incident, hits


def test_tree(exe):
    rng = np.random.default_rng(124)
    grids = [rng.integers(0, 49, (5, 6, 3), dtype=np.int32) for _ in range(10)]
    grids[0][1, 3] = -1
    grids[2][3, 1:4] = -1
    u, v = np.indices((4, 8))
    # A strip folds back onto itself at z=16. Contacts on slab
    # boundaries must be found once even when a box spans multiple slabs.
    grids += [
        np.stack([8 * u, 4 * np.minimum(v, 7 - v), np.full_like(v, 16)], axis=-1),
        np.stack([8 * u, v, 16 + v], axis=-1),
        np.stack([u, 4 * np.minimum(v, 7 - v), np.where(v < 4, 12 + v, 13 + v)], axis=-1),
    ]
    grids[-3] = grids[-3].copy()
    grids[-3][:, 4:, 2] += np.array([8, 8, 0, 0])
    checked = count = hits = 0
    with tempfile.TemporaryDirectory() as tmp:
        binary, out = Path(tmp) / "v.bin", Path(tmp) / "pairs.tsv"
        for g in grids:
            grid = g.astype(np.int32)
            for alt in (0, 1):
                ref = brute(grid, alt)
                if ref is None:
                    raise ValueError("Bad fixture")
                n, boxes, incident, rows = ref
                grid.tofile(binary)
                for span in (1, 8, 100):
                    data = invoke(exe, g.shape, alt, span, binary, out)
                    actual = sorted(
                        tuple(map(int, l.split())) for l in out.read_text().splitlines()
                    )
                    if (
                        actual,
                        data["triangles"],
                        data["overlapping_boxes"],
                        data["incident_pairs"],
                    ) != (rows, n, boxes, incident):
                        raise ValueError("Tree or slab pruning error")
                    count += 1
                checked += 1
                hits += len(rows)

        flat = np.zeros((2, 2, 3), dtype=np.int32)
        flat.tofile(binary)
        try:
            invoke(exe, flat.shape, 0, 32, binary, out)
        except ValueError as e:
            if "Zero-area triangles: 2" not in str(e):
                raise
        else:
            raise ValueError("Degenerate geometry accepted")
    return {
        "triangulations": checked,
        "tree_runs": count,
        "contacts": hits,
        "rejects_degenerate": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=DEFAULT)
    args = p.parse_args()
    print(
        json.dumps(
            {
                "predicate": test_pairs(args.exe.resolve()),
                "pruning": test_tree(args.exe.resolve()),
            },
            indent=2,
        )
    )
