"""Continuous XY intersection of the seed 1 strip at a fixed scan z.

The strip spans all azimuths. The twelve rotated local views have different
scan heights. This extra view instead traces both models on one unrotated
CT slice. Interpolate the actual dense grid edges, one crossing per column.
No smoothing, registration or tracing of intensity ridges is performed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .benchmark import dump
from .correction import Correction, Refined
from .ct import CHUNK, CT
from .data import Dataset
from .fr20 import FR20, TWO_PI, digest
from .gallery import grayscale
from .strip import REGION, locations, reference_grid
from .surface import VOXEL_UM

Z = 3180
X = (512, 3328)
Y = (1024, 3200)


def read_plane(ct):
    """One slice from each needed chunk. Memory scales with the XY crop."""
    image = np.zeros((Y[1] - Y[0], X[1] - X[0]), np.uint8)
    for j in range(Y[0], Y[1], CHUNK):
        for i in range(X[0], X[1], CHUNK):
            r = ct._chunk((Z // CHUNK, j // CHUNK, i // CHUNK))
            if r:
                y, x = j - Y[0], i - X[0]
                image[y : y + CHUNK, x : x + CHUNK] = np.frombuffer(r, np.uint8).reshape(
                    (CHUNK,) * 3
                )[Z % CHUNK]
    return image


def cut(grid, z):
    """Interpolate each vertical edge crossing the plane from smaller to larger z.

    Never silently choose a branch if the same column meets the plane more
    than once. The polylines approximate sub-cell curvature between columns.
    """
    if grid.ndim != 3 or grid.shape[2] != 3 or not np.isfinite(grid).all():
        raise ValueError("Invalid surface")
    above = grid[..., 2] >= z
    if above[0].any() or not above[-1].all():
        raise ValueError("Cut is not bracketed")
    crossing = above[1:] != above[:-1]
    count = crossing.sum(axis=0)
    if (count != 1).any():
        raise ValueError(f"{int((count != 1).sum())} columns with multiple crossings")
    i = crossing.argmax(axis=0)
    j = np.arange(len(i))
    a, b = grid[i, j].astype(float), grid[i + 1, j].astype(float)
    w = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
    return a + w[:, None] * (b - a), i + w


def bracket(grid, z):
    """Full coefficient bound of eight voxels per spatial component."""
    lo = np.flatnonzero((grid[..., 2] >= z - 8).any(axis=1))
    hi = np.flatnonzero((grid[..., 2] <= z + 8).any(axis=1))
    if not len(lo) or not len(hi) or lo[0] == 0 or hi[-1] == len(grid) - 1:
        raise ValueError("No guaranteed interior interval")
    return int(lo[0]) - 1, int(hi[-1]) + 2


def stats(v):
    return dict(
        zip(("median", "p95", "max"), np.percentile(v, [50, 95, 100]).tolist(), strict=True)
    )


def curves(model, grid):
    start, end = bracket(grid, Z)
    base = grid[start:end]
    new = model.correction.apply(base, inverse=True)
    cols = np.arange(REGION.width)
    turn = np.sqrt(REGION.turns**2 - (cols - (REGION.width - 1) / 2) / (np.pi * model.dr))
    out = {}
    points = []
    for arm, net, vertices in (("reference", model.base, base), ("refined", model, new)):
        p, row = cut(vertices, Z)
        if np.any(p[:, :2] < [X[0], Y[0]]) or np.any(p[:, :2] >= [X[1], Y[1]]):
            raise ValueError("Polyline leaves the CT crop")
        ideal = net.to_spiral(p).astype(float)
        theta = np.arctan2(ideal[:, 1], ideal[:, 2]) / TWO_PI
        lifted = theta + np.rint(turn - theta)
        error = np.abs(np.linalg.norm(ideal[:, 1:], axis=1) / model.dr - lifted)
        length = np.linalg.norm(np.diff(p, axis=0), axis=1)
        points.append(p)
        out[arm] = {
            "crossings": len(p),
            "single_crossing_each_column": True,
            "spiral_row_range": [float(row.min() + start), float(row.max() + start)],
            "polyline_length_mm": float(length.sum() * VOXEL_UM / 1000),
            "step_length_L2": stats(length),
            "absolute_return_error_turns": stats(error),
            "xy": np.round(p[:, :2], 4).tolist(),
        }
    out["separation_L2"] = stats(np.linalg.norm(points[1] - points[0], axis=1))
    return out


def create(data, correction, work, ct, out):
    from PIL import Image

    base = FR20(data.checkpoint(1), data.file("axis"))
    model = Refined(base, Correction.load(correction))
    grid = reference_grid(work, base)
    info = curves(model, grid)
    info.update(
        scan="PHerc0332 20251211183505",
        seed=1,
        z=Z,
        x=list(X),
        y=list(Y),
        L2_micrometres=VOXEL_UM,
        columns=locations().tolist(),
        correction_sha256=digest(correction),
        licence="Derived CT and geometry. Vesuvius Challenge, Scroll Prize, Inc. and contributors. CC BY-NC 4.0.",
    )
    out.mkdir(exist_ok=True, parents=True)
    if (out / "plane.json").exists():
        raise FileExistsError("Use a new output folder")
    raw = read_plane(ct)
    Image.fromarray(raw).save(out / "scan.png")
    Image.fromarray(grayscale(raw)).save(out / "scan.webp", quality=95, method=4)
    dump(out / "ct-chunks.json", dict(sorted(ct.manifest.items())))
    info["sha256"] = {n: digest(out / n) for n in ("scan.png", "scan.webp", "ct-chunks.json")}
    dump(out / "plane.json", info)
    for arm in ("reference", "refined"):
        print(arm, {k: v for k, v in info[arm].items() if k != "xy"})
    print("Separation", info["separation_L2"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--correction", type=Path, default=Path("runs/seed1.npz"))
    p.add_argument("--work", type=Path, default=Path("runs/cache"))
    p.add_argument("--out", type=Path, default=Path("runs/plane"))
    p.add_argument("--ct-cache", type=Path, default=Path("data/ct"))
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    create(
        Dataset(args.data),
        args.correction,
        args.work,
        CT(args.ct_cache, offline=args.offline),
        args.out,
    )
