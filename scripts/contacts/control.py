"""Compare uncorrected FR20 with the exact original atlas on common support.

Sample the same seed, axis, z and turn coordinates and run the same shell
and local cell filters. No contact mask is applied to either input here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from combined import measure
from run import DEFAULT, SCALE, sha256
from screen import REPLAY, encode, read_archive

from spiral_refine.atlas import Band, tile
from spiral_refine.correction import Correction
from spiral_refine.data import Dataset
from spiral_refine.fr20 import FR20
from spiral_refine.surface import Shell, supported_quads

WIDTH = 23901
HEIGHT = 903
SHAPE = HEIGHT, WIDTH, 3


def sample_reference(data, path):
    d = Dataset(data)
    base = FR20(d.checkpoint(1), d.file("axis"))
    shell = Shell(d)
    band = Band()
    z, turns = band.coordinates(base.dr)
    if (len(z), len(turns)) != SHAPE[:2]:
        raise ValueError("Unexpected sampling band")
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = np.empty(SHAPE, np.int32)
    for n, (a, b) in enumerate(band.ranges(WIDTH), 1):
        xyz, ok, _ = tile(base, shell, z, turns, a, b, band.step)
        xyz[~ok] = 0
        p = xyz.astype(np.float64) * (4 * SCALE)
        if not np.isfinite(p).all() or p.min() < 0 or p.max() >= 2**30:
            raise ValueError("Outside integer range")
        stored = p.astype(np.int32)
        if not np.array_equal(stored, p):
            raise ValueError("Rounding required")
        stored[~ok] = -1
        if a and not np.array_equal(out[:, a], stored[:, 0]):
            raise ValueError("Reference seam mismatch")
        out[:, a:b] = stored
        print(f"Sampled original FR20 tile {n}/19", flush=True)
        del xyz, p, stored
    with path.open("xb") as f:
        np.save(f, out, allow_pickle=False)
    sidecar = path.with_suffix(".json")
    with sidecar.open("xb") as f:
        f.write(encode({"seed": 1, "checkpoint": base.sha256, "grid": sha256(path)}))


def select(report, cells):
    pairs = set()
    for i, j in report["triangle_id_pairs"]:
        if cells[divmod(i // 4, WIDTH)] and cells[divmod(j // 4, WIDTH)]:
            pairs.add((i, j))
    return pairs, {t // 4 for p in pairs for t in p}


def compare_sets(a, b):
    return {
        "reference": len(a),
        "refined": len(b),
        "both": len(a & b),
        "only_reference": len(a - b),
        "only_refined": len(b - a),
    }


def compare(a):
    sidecar = json.loads(a.grid.with_suffix(".json").read_text())
    if sha256(a.grid) != sidecar["grid"] or sidecar["seed"] != 1:
        raise ValueError("Reference grid mismatch")
    original = np.load(a.grid, allow_pickle=False, mmap_mode="r")
    if original.shape != SHAPE or original.dtype != np.int32:
        raise ValueError("Wrong grid format")
    a.out.parent.mkdir(exist_ok=True, parents=True)
    report_path = a.out.with_suffix(".reference.json")
    if report_path.exists():
        reference = json.loads(report_path.read_bytes())
        if reference["source"] != sidecar:
            raise ValueError("Reference report mismatch")
    else:
        reference = measure(a.exe, original, 256 * SCALE, a.out.parent)
        reference.update(source=sidecar, z_slab_L0=256)
        with report_path.open("xb") as f:
            f.write(encode(reference))
    print("Original FR20", reference["confirmed_pairs"], "pairs", flush=True)
    refined = json.loads(REPLAY.read_bytes())
    _, actual = read_archive(a.original)
    u, v = original[..., 0] >= 0, actual[..., 0] >= 0
    common = u & v
    cells = supported_quads(common)
    if reference["quads"] != int(supported_quads(u).sum()) or refined["quads"] != int(
        supported_quads(v).sum()
    ):
        raise ValueError("Support mismatch")
    p1, c1 = select(reference, cells)
    p2, c2 = select(refined, cells)
    # Fixed strided readback. This diagnostic compares the archived computation
    # with evaluation on this machine, without changing either geometry.
    rows = slice(0, None, 13)
    cols = slice(0, None, 17)
    ok = common[rows, cols]
    p = original[rows, cols][ok].astype(np.float32) / (4 * SCALE)
    q = actual[rows, cols][ok].astype(np.float32) / (4 * SCALE)
    corr = Correction.load(a.correction)
    corr.require_full()
    if corr.source_sha256 != sidecar["checkpoint"]:
        raise ValueError("Wrong seed or checkpoint")
    err = np.max(np.abs(corr.apply(p, inverse=True) - q), axis=1)
    return {
        "mesh": "PHerc0332 seed 1 before contact masking",
        "source": sidecar,
        "refined_archive_sha256": refined["archive_sha256"],
        "correction_sha256": sha256(a.correction),
        "reference_quads": reference["quads"],
        "refined_quads": refined["quads"],
        "common_quads": int(cells.sum()),
        "common_vertices": int(common.sum()),
        "reference_only_quads": int(reference["quads"] - cells.sum()),
        "refined_only_quads": int(refined["quads"] - cells.sum()),
        "common_support_pairs": compare_sets(p1, p2),
        "common_support_implicated_cells": compare_sets(c1, c2),
        "readback": {
            "row_step": 13,
            "column_step": 17,
            "points": len(err),
            "exact": int((err == 0).sum()),
            "max_abs_L2": float(err.max()),
            "mean_abs_max_axis_L2": float(err.mean(dtype=np.float64)),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--grid",
        type=Path,
        required=True,
        help="New local reference .npy cache, or previous output",
    )
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--correction", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=DEFAULT)
    args = p.parse_args()
    if args.out.exists() or args.grid.suffix != ".npy":
        p.error("Use a fresh output path and an .npy cache")
    if not args.grid.exists():
        sample_reference(args.data, args.grid)
    result = compare(args)
    with args.out.open("xb") as f:
        f.write(encode(result))
    print(json.dumps(result, indent=2))
