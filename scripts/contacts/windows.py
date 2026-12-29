"""Re-sample both sides of the example crossing at one L2 voxel per step.

The two windows are separate meshes. Test them as a pair by inserting one
missing column between them so they have no common cell or vertex.
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import numpy as np
from combined import measure
from mesh import hashes, load_mesh
from plane import SECTION
from run import DEFAULT, SCALE, sha256
from screen import encode, make_mask

from spiral_refine.atlas import Band, check_faces, sample
from spiral_refine.correction import Correction, Refined
from spiral_refine.data import Dataset
from spiral_refine.fr20 import FR20
from spiral_refine.surface import Shell, supported_quads, write_surface

LABELS = ("outer", "inner")


def window(model, cell, radius, shell):
    band = Band()
    units = np.pi * model.dr / band.step
    out = int(np.floor(units * band.outer**2))
    offsets = np.arange((2 * radius + 1) * band.step + 1)
    r, c = cell
    z = (band.first + (r - radius) * band.step + offsets).astype(np.float32)
    t = np.sqrt((out - (c - radius) - offsets / band.step) / units)
    p = sample(model, z, t)
    inside = shell.valid(p, extra_inset=8)
    valid = check_faces(p, inside, 1)
    scaled = p.astype(np.float64) * (4 * SCALE)
    if not np.isfinite(scaled).all() or scaled.min() < 0 or scaled.max() >= 2**30:
        raise ValueError("Coordinates out of range")
    grid = scaled.astype(np.int32)
    if not np.array_equal(scaled, grid):
        raise ValueError("Inexact coordinates")
    grid[~valid] = -1
    return grid, {
        "first_z": int(z[0]),
        "last_z": int(z[-1]),
        "first_turn": float(t[0]),
        "last_turn": float(t[-1]),
        "shell_quads": int(supported_quads(inside).sum()),
        "local_quads": int(supported_quads(valid).sum()),
    }


def join(grids):
    a, b = grids
    if a.shape != b.shape:
        raise ValueError("Mismatched window sizes")
    return np.concatenate((a, np.full_like(a[:, :1], -1), b), axis=1)


def export_pair(dest, model, name, section, shell, exe):
    grids, rows = [], []
    for label, t in zip(LABELS, section["traces"], strict=True):
        g, row = window(model, t["cell"], section["radius_cells"], shell)
        row.update(cell=t["cell"], name=f"{name}-{label}")
        grids.append(g)
        rows.append(row)
    full = join(grids)
    initial = measure(exe, full, 256 * SCALE, dest)
    keep, summary = make_mask(full, initial)
    output = []
    for j, (label, row, grid) in enumerate(zip(LABELS, rows, grids, strict=True)):
        w = grid.shape[1]
        retained = keep[:, j * (w + 1) : j * (w + 1) + w]
        folder = dest / row["name"]
        row.update(
            write_surface(
                folder,
                grid.astype(np.float32) / (4 * SCALE),
                1,
                f"{name.capitalize()} PHerc0332 20251211183505 FR20 seed 1 L0. Local {label} window from nominal cell {tuple(row['cell'])}.",
                valid=retained,
                level=0,
                orientation={"z_direction_is_top_to_bottom": None},
            )
        )
        meta = json.loads((folder / "meta.json").read_bytes())
        key = "/".join(sha256(folder / f"{ax}.tif") for ax in "xyz")
        link = f"https://github.com/ahs19/spiral-refine/crossing/{row['name']}/{key}"
        meta["uuid"] = str(uuid.uuid5(uuid.NAMESPACE_URL, link))
        (folder / "meta.json").write_bytes(encode(meta))
        _, saved = load_mesh(folder, 0)
        if not np.array_equal(saved[..., 0] >= 0, retained) or not np.array_equal(
            saved[retained], grid[retained]
        ):
            raise ValueError("Stored coordinates do not match")
        if row["opposing_triangle_normals"] or row["valid_quads"] != int(
            supported_quads(retained).sum()
        ):
            raise ValueError("Invalid cells or coverage")
        row["sha256"] = hashes(folder)
        output.append(saved)
    final = measure(exe, join(output), 384 * SCALE, dest)
    if final["confirmed_pairs"] or final["quads"] != summary["retained_quads"]:
        raise ValueError("Final support disagrees or contacts remain")
    print(name, summary, flush=True)
    return {
        "windows": rows,
        "combined_width": full.shape[1],
        "before_contact_screen": initial,
        "contact_mask": summary,
        "after_contact_screen": final,
    }


def make(a):
    data = Dataset(a.data)
    base = FR20(data.checkpoint(1), data.file("axis"))
    refined = Refined(base, Correction.load(a.correction))
    shell = Shell(data)
    section = json.loads(SECTION.read_bytes())
    a.out.mkdir(parents=True, exist_ok=False)
    doc = {
        "step_L2": 1,
        "level": 0,
        "radius_cells": section["radius_cells"],
        "input_atlas_sha256": section["archive_sha256"],
        "checkpoint_sha256": base.sha256,
        "correction_sha256": sha256(a.correction),
    }
    for name, model in (("reference", base), ("refined", refined)):
        doc[name] = export_pair(a.out, model, name, section, shell, a.exe)
    (a.out / "windows.json").write_bytes(encode(doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--correction", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=DEFAULT)
    make(p.parse_args())
