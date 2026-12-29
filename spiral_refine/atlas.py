"""A tiled TIFXYZ export of a long fitted spiral. No unverified text labels.

Every adjacent pair of tiles shares one vertex column. A one-column halo
ensures the local face check gives consistent masks along that column.
Nominal coordinates use ds = 2*pi*r*dt with t in turns. This is a convenient
indexing convention, not an area-preserving flattening.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .benchmark import dump
from .correction import Correction, Refined
from .data import Dataset
from .fr20 import FR20, digest
from .surface import Shell, read_xyz, supported_quads, write_surface


@dataclass(frozen=True)
class Band:
    outer: float = 57.5
    inner: float = 11.5
    first: int = 920
    last: int = 8136
    step: int = 8
    cells: int = 1280

    def coordinates(self, dr):
        if not (
            1 <= self.inner < self.outer <= 67
            and 690 <= self.first < self.last < 8395
            and 1 <= self.step <= 24
            and 8 <= self.cells <= 4096
            and 1.0 < dr < 100.0
        ):
            raise ValueError("Invalid atlas extent.")
        z = np.arange(self.first, self.last + 1, self.step, dtype=np.float32)
        units = np.pi * dr / self.step
        out = int(np.floor(units * self.outer**2))
        inside = int(np.ceil(units * self.inner**2))
        turns = np.sqrt(np.arange(out, inside - 1, -1) / units)
        if min(len(turns), len(z)) < 2:
            raise ValueError("Requested band is smaller than one cell")
        return z, turns

    def ranges(self, n):
        for i in range(0, n - 1, self.cells):
            yield i, min(i + self.cells + 1, n)


def check_faces(xyz, valid, step):
    """Remove quads with a reversed second triangle or a long side.

    Local numerical screen only. Does not prove global absence of crossings
    or that a traced surface is following the intended physical sheet.
    """
    a, b, c, d = xyz[:-1, :-1], xyz[:-1, 1:], xyz[1:, :-1], xyz[1:, 1:]
    normal_a = np.cross(b - a, c - a)
    normal_d = np.cross(c - d, b - d)
    shape_bad = np.sum(normal_a * normal_d, axis=-1) <= 0
    horizontal = np.sum(np.diff(xyz, axis=1) ** 2, axis=-1) > (3 * step) ** 2
    vertical = np.sum(np.diff(xyz, axis=0) ** 2, axis=-1) > (3 * step) ** 2
    risky = (
        shape_bad | horizontal[1:] | horizontal[:-1] | vertical[:, 1:] | vertical[:, :-1]
    ) & supported_quads(valid)
    good = valid.copy()
    for k in (0, 1):
        for j in (0, 1):
            good[k : k + len(risky), j : j + risky.shape[1]] &= ~risky
    return good


def sample(model, z, turns):
    phi = (turns % 1.0) * (2 * np.pi)
    r = model.dr * turns
    y = (r * np.sin(phi)).astype(np.float32)
    x = (r * np.cos(phi)).astype(np.float32)
    points = np.empty((len(z), len(turns), 3), np.float32)
    rows = max(1, 160_000 // len(turns))
    for k in range(0, len(z), rows):
        view = points[k : k + rows]
        view[..., 0] = z[k : k + rows, None]
        view[..., 1] = y
        view[..., 2] = x
        view[:] = model.to_scan(view)
    return points


def tile(model, shell, z, turns, i, j, step):
    """Sample with a one-column halo, then trim the halo before writing."""
    lo, hi = max(i - 1, 0), min(j + 1, len(turns))
    xyz = sample(model, z, turns[lo:hi])
    valid = shell.valid(xyz, extra_inset=8)
    good = check_faces(xyz, valid, step)
    trim = slice(i - lo, j - lo)
    return xyz[:, trim], good[:, trim], valid[:, trim]


def verify_tile(path, expected, mask, level=0):
    """Read all XYZ TIFF pixels and compare including holes and level."""
    loaded = read_xyz(path)
    if (
        loaded.shape != expected.shape
        or not np.array_equal(loaded[mask], expected[mask] * (4 if level == 0 else 1))
        or not np.all(loaded[~mask] == -1)
    ):
        raise ValueError(f"Failed TIFXYZ round trip in {path}")
    return loaded[:, 0], loaded[:, -1]


def index_tiles(band, model, z, turns, rows):
    for a, b in itertools.pairwise(rows):
        if a["stop"] != b["start"] + 1:
            raise ValueError("Wrong tile overlap")
    quads = sum(r["valid_quads"] for r in rows)
    return {
        "scan": "PHerc0332 20251211183505",
        "seed": model.seed,
        "level": 0,
        "band": asdict(band),
        "rows": len(z),
        "columns": len(turns),
        "nominal_first_turn": float(turns[0]),
        "nominal_last_turn": float(turns[-1]),
        "valid_quads": quads,
        "all_quads": (len(z) - 1) * (len(turns) - 1),
        "nominal_cm2": sum(r["nominal_cm2"] for r in rows),
        "triangle_area_cm2": sum(r["triangle_area_cm2"] for r in rows),
        "opposing_triangle_normals": sum(r["opposing_triangle_normals"] for r in rows),
        "tiles": rows,
    }


def export_atlas(out, model, shell, band=Band(), progress=print):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    z, t = band.coordinates(model.dr)
    prev = None
    inventory = []
    spans = list(band.ranges(len(t)))
    for k, (i, j) in enumerate(spans):
        name = f"PHerc0332-s{model.seed}-{k + 1:02d}"
        xyz, mask, inside = tile(model, shell, z, t, i, j, band.step)
        old = int(supported_quads(inside).sum())
        label = f"PHerc0332 20251211183505, refined FR20 seed {model.seed}, L0, columns {i} to {j - 1}."
        path = out / name
        record = write_surface(
            path,
            xyz,
            band.step,
            label,
            valid=mask,
            level=0,
            orientation={"z_direction_is_top_to_bottom": None},
        )
        first, last = verify_tile(path, xyz, mask)
        if prev is not None and not np.array_equal(prev, first):
            raise ValueError(f"Shared edge of tile {name} did not match")
        prev = last.copy()
        if record["opposing_triangle_normals"]:
            raise ValueError("Found opposing triangle normals after screening")
        record.update(
            directory=name,
            start=i,
            stop=j,
            first_turn=float(t[i]),
            last_turn=float(t[j - 1]),
            shell_quads=old,
            removed_quads=old - record["valid_quads"],
            sha256={f.name: digest(f) for f in sorted(path.iterdir())},
        )
        inventory.append(record)
        del xyz, mask, inside
        progress(f"Verified tile {k + 1}/{len(spans)} with {record['valid_quads']:,} faces.")
    result = index_tiles(band, model, z, t, inventory)
    dump(out / "index.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--seed", type=int, choices=(1, 2), default=1)
    p.add_argument("--correction", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    for name, default in asdict(Band()).items():
        p.add_argument("--" + name, type=type(default), default=default)
    args = p.parse_args()
    d = Dataset(args.data)
    base = FR20(d.checkpoint(args.seed), d.file("axis"))
    model = Refined(base, Correction.load(args.correction))
    band = Band(**{name: getattr(args, name) for name in asdict(Band())})
    report = export_atlas(args.out, model, Shell(d), band)
    print(json.dumps({k: v for k, v in report.items() if k != "tiles"}, indent=2))
    print(
        "Local shape checks only. Before use, check contacts across the entire mesh. "
        "See https://github.com/ahs19/spiral-refine/blob/v0.1.1/docs/contacts.md",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
