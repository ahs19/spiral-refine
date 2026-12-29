"""Check one PHerc0332 TIFXYZ and optionally mask both sides of each contact.

This is a single-grid operation. Use screen.py across all 19 shared tiles
of the standard atlas. Testing each tile separately misses inter-tile pairs.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import tifffile
from combined import measure
from run import DEFAULT, SCALE, sha256
from screen import KEYS, encode, make_mask

from spiral_refine.surface import XYZ_SHAPE, read_xyz, supported_quads, write_surface


def hashes(folder):
    return {k: sha256(folder / k) for k in (*KEYS, "mask.tif") if (folder / k).is_file()}


def load_mesh(folder, level):
    meta = json.loads((folder / "meta.json").read_bytes())
    source = str(meta.get("source", ""))
    if meta.get("format") != "tifxyz" or level not in (0, 2):
        raise ValueError("Expected L0 or L2 TIFXYZ")
    if meta.get("spiral_refine_level", level) != level or any(
        int(tag) != level for tag in re.findall(r"\bL([0-9]+)\b", source)
    ):
        raise ValueError("Mesh level mismatch")
    if any(k != "0332" for k in re.findall(r"\bPHerc(\d+)\b", source, re.IGNORECASE)) or any(
        k != "20251211183505" for k in re.findall(r"\b(20\d{12})\b", source)
    ):
        raise ValueError("Wrong scan")
    for axis in "xyz":
        with tifffile.TiffFile(folder / f"{axis}.tif") as f:
            if len(f.pages) != 1 or f.pages[0].dtype != np.float32 or len(f.pages[0].shape) != 2:
                raise ValueError("Expected one float32 TIFF plane per axis")
    xyz = read_xyz(folder)
    missing = np.all(xyz == -1, axis=2)
    xyz[missing] = 0
    if level == 0:
        xyz /= 4
    if not np.isfinite(xyz).all() or xyz.min() < 0 or np.any(xyz >= XYZ_SHAPE):
        raise ValueError("Invalid or out-of-bounds coordinates")
    if not supported_quads(~missing).any():
        raise ValueError("No complete cells")
    scaled = xyz.astype(np.float64) * (4 * SCALE)
    grid = scaled.astype(np.int32)
    if not np.array_equal(grid, scaled):
        raise ValueError("Coordinates cannot be represented exactly at 1/4096 L0")
    grid[missing] = -1
    return meta, grid


def save_filtered(out, level, meta, grid, keep):
    scales = meta.get("scale")
    if (
        not isinstance(scales, list)
        or len(scales) != 2
        or not all(type(x) in (float, int) and 0 < x < np.inf for x in scales)
        or scales[0] != scales[1]
    ):
        raise ValueError("A new export needs equal positive scale on both axes")
    factor = 4 if level == 0 else 1
    step = 1 / (factor * scales[0])
    if not supported_quads(keep).any():
        raise ValueError("No cells remain after masking")
    source = str(meta.get("source", "")) + " | Spiral Refine contact mask"
    write_surface(
        out,
        grid.astype(np.float32) / (4 * SCALE),
        step,
        source,
        valid=keep,
        level=level,
        orientation=meta.get("grid_orientation"),
    )
    _, saved = load_mesh(out, level)
    if not np.array_equal(keep, saved[..., 0] >= 0) or not np.array_equal(grid[keep], saved[keep]):
        raise ValueError("Readback differs from intended support")
    return saved


def check(a):
    for dest in (a.report, a.screened):
        if dest and (
            a.source.resolve() == dest.resolve() or a.source.resolve() in dest.resolve().parents
        ):
            raise ValueError("Write outside the original mesh")
    if a.report.exists() or (a.screened and a.screened.exists()):
        raise FileExistsError("Use new report and mesh paths")
    if a.screened and (
        a.screened.resolve() == a.report.resolve()
        or a.screened.resolve() in a.report.resolve().parents
    ):
        raise ValueError("Put the report outside the new mesh directory")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    meta, grid = load_mesh(a.source, a.level)
    report = measure(a.exe, grid, 256 * SCALE, a.report.parent)
    keep, mask = make_mask(grid, report)
    result = {
        "input_sha256": hashes(a.source),
        "level": a.level,
        "rows": grid.shape[0],
        "columns": grid.shape[1],
        "input": report,
        "proposed_mask": mask,
    }
    print(
        f"Input had {report['confirmed_pairs']} contact pairs in {report['affected_quads']} cells."
    )
    if a.screened:
        saved = save_filtered(a.screened, a.level, meta, grid, keep)
        final = measure(a.exe, saved, 384 * SCALE, a.report.parent)
        if final["confirmed_pairs"] or final["quads"] != mask["retained_quads"]:
            raise ValueError("Unexpected contacts or coverage in output")
        result.update(screened=final, output_sha256=hashes(a.screened))
        print(f"Verified {final['quads']} retained cells with no remaining contacts.")
    with a.report.open("xb") as f:
        f.write(encode(result))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path, help="One TIFXYZ directory")
    p.add_argument("--level", required=True, choices=(0, 2), type=int)
    p.add_argument("--report", required=True, type=Path, help="New JSON file")
    p.add_argument(
        "--screened", type=Path, help="Optional new TIFXYZ directory to write and check"
    )
    p.add_argument("--exe", type=Path, default=DEFAULT)
    check(p.parse_args())
