"""Load every exported surface with the original Villa TIFXYZ reader on CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from spiral_refine.benchmark import dump
from spiral_refine.fr20 import digest
from spiral_refine.surface import read_xyz


def check_tile(path, expected):
    from tifxyz import load_tifxyz

    mesh = load_tifxyz(str(path))
    xyz = mesh.zyxs.numpy()[..., ::-1]
    if not np.array_equal(xyz, read_xyz(path)):
        raise ValueError("Different TIFF coordinates")
    valid = mesh.valid_vertex_mask.numpy()
    if not np.all(xyz[~valid] == -1) or not np.all(np.isfinite(xyz[valid])):
        raise ValueError("Malformed invalid vertices")
    if expected["valid_vertices"] != int(valid.sum()):
        raise ValueError("Different counts of vertices")
    if expected["valid_quads"] != int(mesh.valid_quad_mask.sum().item()):
        raise ValueError("Different counts of faces")
    meta = json.loads((path / "meta.json").read_text())
    if not np.isclose(mesh.area.item(), meta["area_vx2"]) or mesh.uuid != meta["uuid"]:
        raise ValueError("Different mesh metadata")
    for file, key in expected.get("sha256", {}).items():
        if digest(path / file) != key:
            raise ValueError("File digest differs from atlas manifest")
    return xyz[:, 0].copy(), xyz[:, -1].copy(), mesh.uuid


def check(out, example, atlas=None, crossing=None):
    import torch

    demo = json.loads((example / "demo.json").read_text())
    ids = set()
    report = {"torch": str(torch.__version__), "example": {}}
    for folder, entry in (("reference", "before"), ("expected", "after")):
        _, _, uid = check_tile(example / folder, demo[entry])
        ids.add(uid)
        report["example"][folder] = demo[entry]["valid_quads"]
    if len(ids) != 2:
        raise ValueError("Examples share an identifier")
    if atlas:
        data = json.loads((atlas / "index.json").read_text())
        count = 0
        prev = None
        tiles = data["tiles"]
        for row in tiles:
            first, prev_next, uid = check_tile(atlas / row["directory"], row)
            if uid in ids:
                raise ValueError("Duplicate identifier")
            ids.add(uid)
            if prev is not None and not np.array_equal(prev, first):
                raise ValueError("Boundary disagreement")
            prev = prev_next
            count += row["valid_quads"]
        if count != data["valid_quads"]:
            raise ValueError("Inconsistent total")
        report["atlas"] = {
            "tiles": len(tiles),
            "valid_quads": count,
            "shared_edges": len(tiles) - 1,
        }
    if crossing:
        data = json.loads((crossing / "windows.json").read_bytes())
        report["crossing"] = {}
        for arm in ("reference", "refined"):
            rows = data[arm]["windows"]
            if [r["name"] for r in rows] != [arm + "-outer", arm + "-inner"]:
                raise ValueError("Unexpected window names or order")
            for row in rows:
                _, _, uid = check_tile(crossing / row["name"], row)
                if uid in ids:
                    raise ValueError("Duplicate window identifier")
                ids.add(uid)
                report["crossing"][row["name"]] = row["valid_quads"]
    report["distinct_mesh_ids"] = len(ids)
    dump(out, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--example", type=Path, default=Path("examples/region-04"))
    p.add_argument("--atlas", type=Path)
    p.add_argument("--crossing", type=Path, help="Optional paired high-resolution TIFXYZ windows.")
    p.add_argument("--out", type=Path, default=Path("runs/mesh-check.json"))
    args = p.parse_args()
    check(args.out, args.example, args.atlas, args.crossing)
