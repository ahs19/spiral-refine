"""Test the transfer step on all vertices of the uncorrected control atlas.

Use the exact reference grid from control.py. Preserve its support. No new
shell check, local filter or contact mask is applied to the moved grid.
Report both the full transfer and the comparison on common cells.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from combined import measure
from control import SHAPE, compare_sets, select
from run import DEFAULT, SCALE, sha256
from screen import REPLAY, encode, read_archive

from spiral_refine.correction import Correction
from spiral_refine.surface import XYZ_SHAPE, supported_quads


def move(reference, field):
    target = np.full(reference.shape, -1, dtype=np.int32)
    digest = hashlib.sha256()
    for row in range(0, len(reference), 8):
        sl = slice(row, row + 8)
        part = reference[sl]
        valid = part[..., 0] >= 0
        p = part[valid].astype(np.float32) / (4 * SCALE)
        if not np.array_equal(p.astype(np.float64) * (4 * SCALE), part[valid]):
            raise ValueError("Inexact reference input")
        if len(p):
            q = field.apply(p, inverse=True)
            if not np.isfinite(q).all() or q.min() < 0 or np.any(q >= XYZ_SHAPE):
                raise ValueError("Transferred coordinate outside the scan")
            scaled = q.astype(np.float64) * (4 * SCALE)
            tmp = scaled.astype(np.int32)
            if not np.array_equal(tmp, scaled):
                raise ValueError("Transfer would require rounding")
            target[sl][valid] = tmp
        digest.update(target[sl].astype("<i4", copy=False).tobytes())
        if row % 160 == 0:
            print("Transferred", min(row + 8, len(reference)), "rows", flush=True)
    if not np.array_equal(reference[..., 0] >= 0, target[..., 0] >= 0):
        raise ValueError("Changed input support")
    return target, digest.hexdigest()


def stats(moved, old, common):
    count = equal = worst = total = 0
    for row in range(0, len(common), 32):
        sl = slice(row, row + 32)
        valid = common[sl]
        d = np.abs(moved[sl][valid] - old[sl][valid]).max(axis=1)
        count += len(d)
        total += int(d.sum(dtype=np.int64))
        equal += int((d == 0).sum())
        worst = max(worst, int(d.max(initial=0)))
    return {
        "vertices": count,
        "exact": equal,
        "mean_max_axis_L2": total / (count * 4 * SCALE),
        "max_abs_L2": worst / (4 * SCALE),
    }


def contrast(a, b):
    return {
        "triangle_pairs": compare_sets(a[0], b[0]),
        "implicated_cells": compare_sets(a[1], b[1]),
    }


def transfer(a):
    original = np.load(a.grid, allow_pickle=False, mmap_mode="r")
    control = json.loads(a.control.read_bytes())
    sidecar = json.loads(a.grid.with_suffix(".json").read_bytes())
    if original.dtype != np.int32 or original.shape != SHAPE:
        raise ValueError("Wrong grid")
    if sidecar != control["source"] or sidecar["seed"] != 1 or sha256(a.grid) != sidecar["grid"]:
        raise ValueError("Inconsistent control")
    correction = Correction.load(a.correction)
    correction.require_full()
    if (
        correction.source_sha256 != sidecar["checkpoint"]
        or sha256(a.correction) != control["correction_sha256"]
    ):
        raise ValueError("Wrong correction or source model")
    report = json.loads(a.control.with_suffix(".reference.json").read_bytes())
    if report["source"] != sidecar:
        raise ValueError("Grid and report differ")
    moved, digest = move(original, correction)
    del original, correction
    print("All moved vertices checked", flush=True)
    _, archived = read_archive(a.original)
    combined = json.loads(REPLAY.read_bytes())
    u = moved[..., 0] >= 0
    valid = u & (archived[..., 0] >= 0)
    cells = supported_quads(u)
    both = supported_quads(valid)
    readback = stats(moved, archived, valid)
    del archived
    if (
        int(both.sum()) != control["common_quads"]
        or int(cells.sum()) != control["reference_quads"]
    ):
        raise ValueError("Different support")
    if readback["vertices"] != control["common_vertices"]:
        raise ValueError("Inconsistent common vertices")
    result = measure(a.exe, moved, 256 * SCALE, a.out.parent)
    if result["quads"] != report["quads"]:
        raise ValueError("Different quad count")
    before = select(report, cells)
    after = select(result, cells)
    old = select(combined, both)
    new = select(result, both)
    return {
        "scan": "PHerc0332 20251211183505",
        "seed": 1,
        "input_grid": sidecar,
        "correction_sha256": control["correction_sha256"],
        "input_archive": combined["archive_sha256"],
        "transfer_grid_sha256_le_i32": digest,
        "z_slab_L0": 256,
        "moved": result,
        "matched_to_archived": readback,
        "reference_quads": int(cells.sum()),
        "common_quads": int(both.sum()),
        "full_input_vs_moved": contrast(before, after),
        "common_input_vs_moved": contrast(select(report, both), new),
        "common_archive_vs_moved": {
            "identical_pair_sets": old[0] == new[0],
            "identical_cell_sets": old[1] == new[1],
            "pairs_in_both": len(old[0] & new[0]),
            "only_archived": len(old[0] - new[0]),
            "only_moved": len(new[0] - old[0]),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--correction", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=DEFAULT)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result = transfer(a)
    with a.out.open("xb") as f:
        f.write(encode(result))
    print(json.dumps({k: v for k, v in result.items() if k != "moved"}, indent=2))
