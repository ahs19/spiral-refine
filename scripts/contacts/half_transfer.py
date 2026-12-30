"""Check half-strength motion on exactly the same unscreened seed 1 FR20 grid.

The control and full-strength results must refer to this very input grid.
No cells are added or pruned and no settings are selected using this check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from combined import measure
from control import SHAPE, select
from run import DEFAULT, SCALE, sha256
from screen import encode
from transfer import contrast, move

from spiral_refine.correction import Correction
from spiral_refine.strength import half_strength
from spiral_refine.surface import supported_quads


def check(a):
    reference = np.load(a.grid, allow_pickle=False, mmap_mode="r")
    sidecar = json.loads(a.grid.with_suffix(".json").read_bytes())
    full = json.loads(a.transfer.read_bytes())
    base = json.loads(a.reference.read_bytes())
    if (
        reference.dtype != np.int32
        or reference.shape != SHAPE
        or sidecar["seed"] != 1
        or sha256(a.grid) != sidecar["grid"]
        or base["source"] != sidecar
        or full["input_grid"] != sidecar
        or sha256(a.correction) != full["correction_sha256"]
    ):
        raise ValueError("Use the same seed 1 grid and full correction as the two control reports")
    field = half_strength(Correction.load(a.correction).require_full())
    if field.source_sha256 != sidecar["checkpoint"]:
        raise ValueError("Wrong source model")
    target, checksum = move(reference, field)
    cells = supported_quads(reference[..., 0] >= 0)
    del reference, field
    result = measure(a.exe, target, 256 * SCALE, a.out.parent)
    arms = {"reference": base, "half": result, "full": full["moved"]}
    if any(r["quads"] != int(cells.sum()) for r in arms.values()):
        raise ValueError("Different coverage")
    masks = {name: select(rep, cells) for name, rep in arms.items()}
    summary = {}
    for name, (pairs, indices) in masks.items():
        if len(pairs) != arms[name]["confirmed_pairs"]:
            raise ValueError("Found a pair outside the common grid")
        local = sum(abs(i // 4 % SHAPE[1] - j // 4 % SHAPE[1]) <= 1 for i, j in pairs)
        summary[name] = {
            "pairs": len(pairs),
            "local_pairs": local,
            "other_pairs": len(pairs) - local,
            "implicated_cells": len(indices),
        }
    return {
        "scan": full["scan"],
        "input_grid": sidecar,
        "full_correction_sha256": full["correction_sha256"],
        "half_grid_sha256_le_i32": checksum,
        "z_slab_L0": 256,
        "quads": int(cells.sum()),
        "summary": summary,
        "reference_vs_half": contrast(masks["reference"], masks["half"]),
        "half_vs_full": contrast(masks["half"], masks["full"]),
        "half": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=DEFAULT)
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--transfer", type=Path, required=True)
    p.add_argument("--correction", type=Path, required=True, help="Full seed 1 NPZ")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    saved = check(args)
    with args.out.open("xb") as fp:
        fp.write(encode(saved))
    print(saved["summary"])
