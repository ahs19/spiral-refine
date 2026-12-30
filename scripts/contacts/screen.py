"""Rebuild the seed 1 atlas with gaps at confirmed contacts.

For v0.1.0 the supplied pair list is replayable. Fresh locally regenerated
meshes require a new exhaustive test because their coordinates can differ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import uuid
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
from combined import independent, indices, measure
from run import DEFAULT, SCALE, SHA, block, mesh, sha256

from spiral_refine.atlas import Band
from spiral_refine.surface import read_xyz, supported_quads, write_surface

ROOT = "PHerc0332-atlas/atlas/"
KEYS = ("meta.json", "x.tif", "y.tif", "z.tif")
REPLAY = Path(__file__).resolve().parents[2] / "results/contacts/atlas-combined.json"


def encode(obj):
    return (json.dumps(obj, allow_nan=False, indent=2) + "\n").encode("utf8")


def check_index(index):
    if (index["scan"], index["level"], index["seed"], index["band"]) != (
        "PHerc0332 20251211183505",
        0,
        1,
        asdict(Band()),
    ):
        raise ValueError("Expected the standard PHerc0332 FR20 seed 1 atlas in L0")
    n = int(index["columns"])
    if index["rows"] != 903 or n != 23901 or len(index["tiles"]) != 19:
        raise ValueError("Unexpected coverage")
    for j, (t, (a, b)) in enumerate(zip(index["tiles"], Band().ranges(n), strict=True), 1):
        if (t["start"], t["stop"], t["directory"]) != (a, b, f"PHerc0332-s1-{j:02d}"):
            raise ValueError("Bad tiling")
        if set(t["sha256"]) != set(KEYS):
            raise ValueError("Unexpected tile members")


class Directory:
    def __init__(self, root):
        self.root = root

    def read(self, name):
        return (self.root / name).read_bytes()


def read_fresh(folder):
    reader = Directory(folder)
    index = json.loads(reader.read("index.json"))
    check_index(index)
    grid = np.empty((903, 23901, 3), dtype=np.int32)
    for i, t in enumerate(index["tiles"]):
        name = t["directory"]
        for file in KEYS:
            if sha256(folder / name / file) != t["sha256"][file]:
                raise ValueError("Changed TIFXYZ or metadata")
        tile = block(reader, name)
        a, b = t["start"], t["stop"]
        if tile.shape != (903, b - a, 3) or (i and not np.array_equal(grid[:, a], tile[:, 0])):
            raise ValueError("Tile shape or seam mismatch")
        grid[:, a:b] = tile
    return index, grid


def read_archive(path):
    if sha256(path) != SHA["atlas"]:
        raise ValueError("Use PHerc0332-atlas.zip from v0.1.0 with --original")
    with zipfile.ZipFile(path) as z:
        index = json.loads(z.read(ROOT + "index.json"))
        check_index(index)
        grid, _, _ = mesh(z, "atlas")
    return index, grid


def make_mask(xyz, report):
    rows, cols, _ = xyz.shape
    old = xyz[..., 0] >= 0
    cells = supported_quads(old)
    if (
        report["quads"] != int(cells.sum())
        or report["zero_area"]
        or report["triangles"] != 4 * report["quads"]
    ):
        raise ValueError("Report and grid differ")
    pairs = report["triangle_id_pairs"]
    if report["confirmed_pairs"] != len(pairs) or len(set(map(tuple, pairs))) != len(pairs):
        raise ValueError("Pair count mismatch")
    if report["nonincident_contacts"] + report["beyond_incidence"] != len(pairs):
        raise ValueError("Defect totals differ")
    selected = set()
    for i, j in pairs:
        if not 0 <= i < j < 4 * rows * cols or (i // 4 == j // 4 and i // 2 != j // 2):
            raise ValueError("Incompatible triangle pair")
        for k in (i, j):
            r, c = divmod(k // 4, cols)
            if r >= rows - 1 or c >= cols - 1 or not cells[r, c]:
                raise ValueError("Defect outside original mesh support")
            selected.add((r, c))
        if not independent(indices(i, cols), indices(j, cols), xyz):
            raise ValueError("Unconfirmed defect in input")
    if sorted(selected) != sorted(map(tuple, report["quad_indices"])):
        raise ValueError("Index and pairs disagree")
    keep = old.copy()
    for r, c in selected:
        keep[r : r + 2, c : c + 2] = False
    after = supported_quads(keep)
    if np.any(after & ~cells):
        raise ValueError("Support grew")
    return keep, {
        "strategy": "Mask all four vertices of both quads in every confirmed pair.",
        "input_quads": int(cells.sum()),
        "triangle_pair_defects": len(pairs),
        "affected_quads": len(selected),
        "vertices_masked": int(old.sum() - keep.sum()),
        "quads_removed": int(cells.sum() - after.sum()),
        "retained_quads": int(after.sum()),
        "retained_vertices": int(keep.sum()),
    }


def export(out, index, xyz, report):
    check_index(index)
    keep, summary = make_mask(xyz, report)
    if summary["input_quads"] != index["valid_quads"]:
        raise ValueError("Input index has different coverage")
    out.mkdir(parents=True, exist_ok=False)
    inventory = []
    last = None
    for t in index["tiles"]:
        a, b = t["start"], t["stop"]
        name = t["directory"]
        path = out / name
        mask = keep[:, a:b]
        # Integer grid units to L2. Use double for the scale conversion.
        points = (xyz[:, a:b].astype(np.float64) / (4 * SCALE)).astype(np.float32)
        label = f"PHerc0332 20251211183505, refined FR20 seed 1, L0, columns {a} to {b - 1}. Contact mask v0.1.1."
        rec = write_surface(
            path,
            points,
            8,
            label,
            valid=mask,
            level=0,
            orientation={"z_direction_is_top_to_bottom": None},
        )
        if rec["opposing_triangle_normals"] or rec["valid_vertices"] != int(mask.sum()):
            raise ValueError("Invalid retained support")
        data = read_xyz(path)
        if not np.all(data[~mask] == -1) or not np.array_equal(
            data[mask].astype(np.float64) * SCALE, xyz[:, a:b][mask]
        ):
            raise ValueError("A retained coordinate changed")
        if last is not None and not np.array_equal(last, data[:, 0]):
            raise ValueError("Inconsistent masked seam")
        last = data[:, -1].copy()
        # Give this revision a stable new ID for each distinct coordinate grid.
        meta = json.loads((path / "meta.json").read_text())
        key = hashlib.sha256(data.astype("<f4", copy=False).tobytes()).hexdigest()
        meta["uuid"] = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"https://github.com/ahs19/spiral-refine/atlas/0.1.1/{name}/{key}",
            )
        )
        (path / "meta.json").write_bytes(encode(meta))
        rec.update(
            directory=name,
            start=a,
            stop=b,
            first_turn=t["first_turn"],
            last_turn=t["last_turn"],
            shell_quads=t["shell_quads"],
            removed_quads=t["shell_quads"] - rec["valid_quads"],
            contact_quads_removed=t["valid_quads"] - rec["valid_quads"],
            sha256={f: sha256(path / f) for f in KEYS},
        )
        inventory.append(rec)
    if sum(t["valid_quads"] for t in inventory) != summary["retained_quads"]:
        raise ValueError("Different joint and tiled quad counts")
    result = {
        k: index[k]
        for k in (
            "scan",
            "seed",
            "level",
            "band",
            "rows",
            "columns",
            "nominal_first_turn",
            "nominal_last_turn",
            "all_quads",
        )
    }
    for key in (
        "valid_quads",
        "nominal_cm2",
        "triangle_area_cm2",
        "opposing_triangle_normals",
    ):
        result[key] = sum(t[key] for t in inventory)
    result.update(contact_mask=summary, tiles=inventory)
    (out / "index.json").write_bytes(encode(result))
    print(json.dumps(summary, indent=2))


def read_report(path):
    """Accept LF and Windows CRLF serialisations of the same pinned report."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if (
        hashlib.sha256(raw).hexdigest()
        != "5c0228acf2226a18f7628d028211566de44c2668b92ea213b009f1ff045b0321"
    ):
        raise ValueError("Published report changed")
    report = json.loads(raw)
    if report["archive_sha256"] != SHA["atlas"]:
        raise ValueError("No matching archived report")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--original", type=Path, help="Verified v0.1.0 atlas ZIP for the published mask"
    )
    mode.add_argument("--source", type=Path, help="New local atlas directory to check and screen")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=DEFAULT)
    p.add_argument("--report", type=Path, help="New path for the input test with --source")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.original:
        if args.report:
            p.error("--report is for fresh runs only")
        index, xyz = read_archive(args.original)
        report = read_report(REPLAY)
    else:
        if not args.report or args.report.exists():
            p.error("Select an unused --report path for a fresh evaluation")
        index, xyz = read_fresh(args.source)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        report = measure(args.exe, xyz, 256 * SCALE, args.report.parent)
        report.update(source_index_sha256=sha256(args.source / "index.json"))
        with args.report.open("xb") as fp:
            fp.write(encode(report))
    export(args.out, index, xyz, report)


if __name__ == "__main__":
    main()
