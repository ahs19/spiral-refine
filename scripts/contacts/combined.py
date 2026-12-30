"""Check both diagonal choices, including mixed choices and shared vertices."""

from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from run import ARMS, DEFAULT, SCALE, face, invoke, mesh, verified_archive
from validate import normal, oracle, segment


def indices(code, width):
    return face(2 * (code // 4) + code % 2, width, (code // 2) % 2)


def coordinates(vertices, grid):
    return tuple(tuple(map(int, grid[ij])) for ij in vertices)


def independent(a, b, grid):
    """Any overlap outside a shared vertex or edge is a defect.

    For one common corner the farthest endpoint on a common ray lies on
    one of the two opposite edges. For a common edge, test coplanarity
    and the dot product of the two inward vectors normal to that edge.
    """
    from validate import cross, dot, sub

    p, q = coordinates(a, grid), coordinates(b, grid)
    shared = sorted(set(a) & set(b))
    if not shared:
        return oracle(p, q)
    if len(shared) == 1:
        a0, a1 = [v for v in a if v not in shared]
        b0, b1 = [v for v in b if v not in shared]
        return segment(*coordinates([a0, a1], grid), q, normal(q)) or segment(
            *coordinates([b0, b1], grid), p, normal(p)
        )
    if len(shared) != 2:
        raise ValueError("Duplicate face")
    x, y = coordinates(shared, grid)
    u, v = [coordinates([i for i in tri if i not in shared], grid)[0] for tri in (a, b)]
    arm = sub(y, x)
    nu, nv = cross(arm, sub(u, x)), cross(arm, sub(v, x))
    return dot(nu, sub(v, x)) == 0 and dot(nu, nv) > 0


def incident_count(valid):
    """All four triangles per quad. Pairs within alternative diagonals are removed."""
    q = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    d = np.zeros(valid.shape, dtype=np.uint8)
    for a in (d[:-1, :-1], d[:-1, 1:], d[1:, :-1], d[1:, 1:]):
        a += q
    counts = np.array([i * 3 * (3 * i - 1) // 2 for i in range(5)], dtype=np.uint8)
    # Each of four triplets uses a given corner in three cases. Within
    # a quad, six unordered pairs share two vertices, and four of those
    # pairs use conflicting diagonals. On a common cell boundary two
    # possible triangles on either side use the whole edge.
    nq = int(q.sum())
    shared_edges = int((q[1:] & q[:-1]).sum()) + int((q[:, 1:] & q[:, :-1]).sum())
    return int(counts[d].sum()) - 10 * nq - 4 * shared_edges


def validated(grid, stats, hits):
    h, w, _ = grid.shape
    valid = grid[..., 0] >= 0
    if stats["incident_pairs"] != incident_count(valid):
        raise ValueError("Incident pair count disagrees with vertex degrees")
    if stats["incompatible_pairs"] != 4 * stats["quads"]:
        raise ValueError("Wrong count of incompatible pairs")
    if stats["triangles"] != 4 * stats["quads"] or stats["zero_area"]:
        raise ValueError("Invalid number of triangles")
    if (
        stats["overlapping_boxes"]
        != stats["tested_pairs"] + stats["incident_pairs"] + stats["incompatible_pairs"]
    ):
        raise ValueError("Incomplete candidate accounting")
    rows = sorted(tuple(map(int, s.split())) for s in hits.read_text().splitlines())
    if len(rows) != stats["nonincident_contacts"] + stats["beyond_incidence"] or len(rows) != len(
        set(rows)
    ):
        raise ValueError("Wrong number of defects")
    selected = set()
    per_kind = {}
    for i, j in rows:
        if not 0 <= i < j < 4 * h * w or (i // 4 == j // 4 and i // 2 != j // 2):
            raise ValueError("Bad pair")
        a, b = indices(i, w), indices(j, w)
        if not independent(a, b, grid):
            raise ValueError(f"Unconfirmed defect {(i, j)}")
        selected.update([i // 4, j // 4])
        d1, d2 = (i // 2) % 2, (j // 2) % 2
        label = ("mixed" if d1 != d2 else f"split{d1}") + (
            "_incident" if set(a) & set(b) else "_separate"
        )
        per_kind[label] = per_kind.get(label, 0) + 1
    return {
        **stats,
        "confirmed_pairs": len(rows),
        "by_kind": dict(sorted(per_kind.items())),
        "affected_quads": len(selected),
        "quad_indices": [divmod(x, w) for x in sorted(selected)],
        "triangle_id_pairs": rows,
    }


def measure(exe, grid, span, folder):
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        binary, hits = Path(tmp) / "mesh.bin", Path(tmp) / "hits.tsv"
        grid.tofile(binary)
        result = invoke(exe, grid.shape, 2, span, binary, hits)
        return validated(grid, result, hits)


def analyse(exe, assets, arm, out, span):
    kind = "atlas" if arm == "atlas" else "strip"
    archive = assets / f"PHerc0332-{kind}.zip"
    checksum, _ = verified_archive(archive, kind)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / f"{arm}-combined.json"
    if dest.exists():
        raise FileExistsError(dest)
    with zipfile.ZipFile(archive) as z:
        grid, count, seams = mesh(z, arm)
    print(f"Checking {arm}   {count:,} cells   all compatible pairs", flush=True)
    stats = measure(exe, grid, span * SCALE, out)
    if stats["quads"] != count:
        raise ValueError("Different support")
    result = {
        "mesh": arm,
        "archive_sha256": checksum,
        "seams_merged": seams,
        "z_slab_L0": span,
        **stats,
    }
    # The two fixed-diagonal independent runs have a different indexing
    # convention. Check complete reported pairs wherever they are present.
    fixed = out / f"{arm}.json"
    if fixed.exists():
        run = json.loads(fixed.read_text())
        if run["asset_sha256"] != checksum:
            raise ValueError("The uniform and combined tests must use the same ZIP")
        saves = run["diagonals"]
        width = grid.shape[1]
        for alt, key in enumerate(("top_right_to_bottom_left", "top_left_to_bottom_right")):

            def single(i):
                return 2 * (i // 4) + i % 2

            reported = sorted(
                [single(i), single(j)]
                for i, j in stats["triangle_id_pairs"]
                if (i // 2) % 2 == (j // 2) % 2 == alt
                and not (set(indices(i, width)) & set(indices(j, width)))
            )
            if reported != saves[key]["triangle_id_pairs"]:
                raise ValueError("Mismatch with uniform triangulation")
    dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(arm, stats["by_kind"], stats["affected_quads"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=DEFAULT)
    p.add_argument("--mesh", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--span", type=int, default=256)
    a = p.parse_args()
    for k in a.mesh:
        analyse(a.exe, a.assets, k, a.out, a.span)
