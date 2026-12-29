"""Verify the strip, the L0 mesh transfer and a direct independent grid export.

This tests numerical interoperability. Even exact correspondence between
the two code paths cannot establish that a surface stays on a single sheet.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from spiral_refine.benchmark import dump
from spiral_refine.correction import Correction, Refined
from spiral_refine.data import Dataset
from spiral_refine.fr20 import FR20, digest
from spiral_refine.strip import REGION
from spiral_refine.surface import (
    Shell,
    Window,
    export_window,
    geometry,
    move_surface,
    read_xyz,
    supported_quads,
)


def valid(a):
    return np.all(np.isfinite(a) & (a >= 0), axis=2)


def accuracy(a, b):
    if a.shape != b.shape:
        raise ValueError("Different mesh shapes")
    x, y = valid(a), valid(b)
    common = x & y
    if not common.any():
        raise ValueError("No overlap")
    d = np.linalg.norm(a[common] - b[common], axis=1)
    if d.max() > 0.01:
        raise ValueError("L0 disagreement over 0.01 voxel")
    return {
        "common_vertices": int(common.sum()),
        "only_first": int((x & ~y).sum()),
        "only_second": int((~x & y).sum()),
        "max_distance_L0": float(d.max()),
        "exactly_equal": bool(np.array_equal(a, b)),
    }


def area_and_stretch(a, b):
    """Lengths on the same valid edges and two-triangle areas on common faces."""
    common = valid(a) & valid(b)
    report = {"common_quads": int(supported_quads(common).sum())}
    for arm, pts in zip(("reference", "refined"), (a, b), strict=True):
        xyz = pts / 4
        report[arm] = geometry(xyz, common)
        for axis, name in enumerate(("rows", "columns")):
            mask = np.take(common, np.arange(1, common.shape[axis]), axis=axis) & np.take(
                common, np.arange(common.shape[axis] - 1), axis=axis
            )
            lengths = np.linalg.norm(np.diff(xyz, axis=axis)[mask], axis=-1)
            report[arm][name + "_L2_median_p95_p99_max"] = np.percentile(
                lengths, [50, 95, 99, 100]
            ).tolist()
    return report


def intensity(folder):
    mask = np.asarray(Image.open(folder / "common-mask.png"), bool)
    a, b = [np.asarray(Image.open(folder / f"{arm}.png")) for arm in ("reference", "refined")]
    if mask.shape != (REGION.height, REGION.width) or any(
        im.shape != mask.shape or im[~mask].any() for im in (a, b)
    ):
        raise ValueError("Invalid intensity raster or mask")
    edges = np.linspace(0, REGION.width - 1, 13).astype(int)
    rows = []
    for k in range(12):
        # Each pixel belongs to one sector. Include the final endpoint once.
        roi = np.s_[:, edges[k] : edges[k + 1] + int(k == 11)]
        use = mask[roi]
        before, after = [im[roi][use].astype(float) for im in (a, b)]
        rows.append(
            {
                "sector": k + 1,
                "n": int(use.sum()),
                "mean_reference": float(before.mean()),
                "mean_refined": float(after.mean()),
                "mean_abs_change": float(np.abs(after - before).mean()),
            }
        )
    if sum(r["n"] for r in rows) != int(mask.sum()):
        raise ValueError("Sector count differs")
    return rows


def check(data, field, folder, villa=False):
    info = json.loads((folder / "strip.json").read_text())
    for name, key in info["sha256"].items():
        if digest(folder / name) != key:
            raise ValueError(f"Changed strip file {name}")
    rows = intensity(folder)
    count = sum(r["n"] for r in rows)
    if count != info["common_mask_count"]:
        raise ValueError("Common totals differ")
    result = {
        "scan": info["scan"],
        "seed": 1,
        "correction_sha256": digest(field),
        "sectors": rows,
        "common": count,
        "total": REGION.width * REGION.height,
        "only_reference": info["reference"]["inside_shell"] - count,
        "only_refined": info["refined"]["inside_shell"] - count,
        "strip_files_checked": len(info["sha256"]),
    }
    base = FR20(data.checkpoint(1), data.file("axis"))
    model = Refined(base, Correction.load(field))
    shell = Shell(data)
    src = folder / "reference.tifxyz"
    dest = folder / "refined.tifxyz"
    a, b = read_xyz(src), read_xyz(dest)
    result["common_mesh"] = area_and_stretch(a, b)
    region = Window(
        REGION.turns, REGION.z, (REGION.width - 1) // 4 + 1, (REGION.height - 1) // 4 + 1, 4
    )
    with tempfile.TemporaryDirectory() as td:
        other = Path(td) / "transfer"
        direct = Path(td) / "direct"
        moved = move_surface(src, other, model.correction, level=0)
        exported = export_window(direct, model, region, shell, level=0)
        result["transfer_vs_refined"] = accuracy(read_xyz(other), b)
        result["direct_vs_refined"] = accuracy(read_xyz(direct), b)
        if not np.array_equal(valid(read_xyz(direct)), valid(b)):
            raise ValueError("Direct export and strip masks differ")
        if villa:
            from check_meshes import check_tile

            paths = (src, dest, other, direct)
            reports = (info["reference"]["mesh"], info["refined"]["mesh"], moved, exported)
            ids = {check_tile(p, r)[2] for p, r in zip(paths, reports, strict=True)}
            if len(ids) != 4:
                raise ValueError("Duplicate mesh IDs")
            result["villa_meshes_checked"] = len(ids)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strip", type=Path, default=Path("runs/strip"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--correction", type=Path, default=Path("runs/seed1.npz"))
    p.add_argument("--out", type=Path, default=Path("runs/diagnostics/strip-check.json"))
    p.add_argument("--villa", action="store_true", help="also run the original Villa reader")
    args = p.parse_args()
    report = check(Dataset(args.data), args.correction, args.strip, args.villa)
    dump(args.out, report)
    print(json.dumps({k: v for k, v in report.items() if k != "sectors"}, indent=2))
