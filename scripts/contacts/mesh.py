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


def exact_grid(l0, missing, units=None):
    """Scale each axis by a positive power of two without rounding any vertex.

    An invertible diagonal map preserves intersections and incidence. The
    exact predicates require integer coordinates in [0, 2**30). Pin the
    same units for the recheck even if filtering removes the finest sample.
    """
    grid = np.empty(l0.shape, dtype=np.int32)
    used = []
    for i, axis in enumerate("xyz"):
        scale = SCALE if units is None else units[i]
        values = l0[..., i] * float(scale)
        while True:
            if values.max() >= 2**30:
                raise ValueError(
                    f"Exact {axis} coordinates exceed the 30-bit checker limit. "
                    "Do not round or treat an unchecked mesh as clear."
                )
            if np.array_equal(values, np.floor(values)):
                break
            if units is not None:
                raise ValueError("Readback needs finer precision than the input")
            scale *= 2
            values *= 2
        used.append(scale)
        grid[..., i] = values
    grid[missing] = -1
    return grid, used


def span(grid, z_units, depth):
    # Ensure that even a triangle across the entire scan fits the slab limit.
    return min(2**30 - 1, max(depth * z_units, 1 + int(grid[..., 2].max()) // 128))


def load_mesh(folder, level, *, units=None):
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
    l0 = xyz.astype(np.float64) * (1 if level == 0 else 4)
    if not np.isfinite(l0).all() or l0.min() < 0 or np.any(l0 >= 4 * np.array(XYZ_SHAPE)):
        raise ValueError("Invalid or out-of-bounds coordinates")
    if not supported_quads(~missing).any():
        raise ValueError("No complete cells")
    grid, used = exact_grid(l0, missing, units)
    return {**meta, "_units_per_L0": used}, grid


def save_filtered(out, level, meta, grid, keep):
    scales = meta.get("scale")
    if (
        not isinstance(scales, list)
        or len(scales) != 2
        or not all(type(x) in (float, int) and 0 < x < np.inf for x in scales)
        or not np.isclose(*scales, rtol=1e-6, atol=0)
    ):
        raise ValueError("A new export needs equal positive scale on both axes")
    factor = 4 if level == 0 else 1
    step = 1 / (factor * scales[0])
    if not supported_quads(keep).any():
        raise ValueError("No cells remain after masking")
    source = str(meta.get("source", "")) + " | Spiral Refine contact mask"
    units = meta["_units_per_L0"]
    l2 = grid.astype(np.float64) / (4 * np.asarray(units, dtype=np.float64))
    xyz = l2.astype(np.float32)
    if not np.array_equal(xyz[keep], l2[keep]):
        raise ValueError("Cannot save coordinates exactly using float32 L2")
    write_surface(
        out,
        xyz,
        step,
        source,
        valid=keep,
        level=level,
        orientation=meta.get("grid_orientation"),
    )
    _, saved = load_mesh(out, level, units=units)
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
    units = meta["_units_per_L0"]
    report = measure(a.exe, grid, span(grid, units[2], 256), a.report.parent)
    keep, mask = make_mask(grid, report)
    result = {
        "input_sha256": hashes(a.source),
        "level": a.level,
        "integer_units_per_L0_xyz": units,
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
        final = measure(a.exe, saved, span(saved, units[2], 384), a.report.parent)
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
