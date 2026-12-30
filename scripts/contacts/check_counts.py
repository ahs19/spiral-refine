"""Check incident-pair totals by counting faces at each grid vertex and edge."""

from __future__ import annotations

import argparse
import io
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
import tifffile
from run import ARMS, verified_archive


def incident(valid, reverse):
    """Sum choose(degree, 2), then subtract every doubly counted shared edge."""
    q = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    d = np.zeros(valid.shape, dtype=np.uint8)
    d[:-1, :-1] += q
    d[:-1, 1:] += q
    d[1:, :-1] += q
    d[1:, 1:] += q
    if reverse:
        d[:-1, :-1] += q
        d[1:, 1:] += q
    else:
        d[:-1, 1:] += q
        d[1:, :-1] += q
    # d is at most 6 on the regular grid with one diagonal convention.
    if d.max() > 6:
        raise ValueError("Impossible vertex degree")
    counts = np.array([i * (i - 1) // 2 for i in range(7)], dtype=np.uint8)
    shared = int(q.sum()) + int((q[1:] & q[:-1]).sum()) + int((q[:, 1:] & q[:, :-1]).sum())
    return int(counts[d].sum()) - shared, int(q.sum())


def support(archive, mesh):
    def mask(name):
        arr = tifffile.imread(io.BytesIO(archive.read(name)))
        return arr >= 0

    if mesh != "atlas":
        return mask(f"PHerc0332-strip/strip/{mesh}.tifxyz/x.tif")
    # Reconstruct the grid from filenames, independently of index.json.
    files = sorted(k for k in archive.namelist() if k.endswith("/x.tif"))
    if len(files) != 19:
        raise ValueError("Wrong tile count")
    tiles = [mask(k) for k in files]
    for a, b in itertools.pairwise(tiles):
        if not np.array_equal(a[:, -1], b[:, 0]):
            raise ValueError("Inconsistent mask at a seam")
    return np.concatenate([tiles[0]] + [t[:, 1:] for t in tiles[1:]], axis=1)


def check(folder, results, mesh):
    kind = "atlas" if mesh == "atlas" else "strip"
    f = folder / f"PHerc0332-{kind}.zip"
    checksum, _ = verified_archive(f, kind)
    with zipfile.ZipFile(f) as archive:
        valid = support(archive, mesh)
    r = json.loads((results / f"{mesh}.json").read_text(encoding="utf8"))
    if r["asset_sha256"] != checksum:
        raise ValueError("Different archive in saved result")
    if (r["rows"], r["columns"]) != valid.shape or r["valid_vertices"] != valid.sum():
        raise ValueError("Support mismatch")
    for alt, k in enumerate(("top_right_to_bottom_left", "top_left_to_bottom_right")):
        expected, quads = incident(valid, alt)
        a = r["diagonals"][k]
        if expected != a["incident_pairs"] or quads != a["quads"]:
            raise ValueError("Number of incident pairs or usable quads differs")
        if a["overlapping_boxes"] - a["tested_pairs"] != expected:
            raise ValueError("Candidate accounting mismatch")
        print(f"{mesh}   {k}   {expected:,} incident pairs verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path(__file__).with_name("results"))
    p.add_argument("--mesh", choices=ARMS, nargs="+", default=ARMS)
    args = p.parse_args()
    for name in args.mesh:
        check(args.assets, args.results, name)
