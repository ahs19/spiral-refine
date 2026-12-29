"""Try the published correction on a real TIFXYZ mesh without network access.

Run from the repository root. Use --prepare only to regenerate the fixture
from a complete, matching seed 1 correction and the published reference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import dump
from .correction import Correction, Refined
from .data import Dataset
from .fr20 import FR20, digest
from .gallery import PLAN
from .surface import Shell, Window, export_window, move_surface, read_xyz

EXAMPLE = Path("examples/region-04")
REGION = Window(*PLAN[3], 181, 113, 4)


def crop(correction, points):
    """Keep every knot that can contribute to the motion of these XYZ points.

    A component of a cubic interpolation of signed bytes divided by 16 is
    at most 8 in absolute value. Even the implicit iteration stays within
    that distance of its starting point over the entire integration.
    """
    p = np.asarray(points, np.float64).reshape(-1, 3)
    if len(p) == 0 or not np.isfinite(p).all():
        raise ValueError("No valid vertices")
    h = correction.spacing
    origin = np.asarray(correction.origin, np.float64)
    lo = np.floor((p.min(axis=0) - 8 - origin) / h).astype(int) - 2
    hi = np.ceil((p.max(axis=0) + 8 - origin) / h).astype(int) + 3
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, correction.coefficients.shape[2::-1])
    if np.any(lo >= hi):
        raise ValueError("Outside the correction grid")
    roi = tuple(slice(i, j) for i, j in zip(lo[::-1], hi[::-1], strict=True))
    data = np.array(correction.coefficients[roi], order="C", copy=True)
    return Correction(data, tuple(origin + lo * h), h, correction.source_sha256)


def create(folder, data, source):
    base = FR20(data.checkpoint(1), data.file("axis"))
    model = Refined(base, Correction.load(source))
    shell = Shell(data)
    folder.mkdir(parents=True, exist_ok=False)
    before = export_window(folder / "reference", base, REGION, shell, 0)
    after = export_window(folder / "expected", model, REGION, shell, 0)
    if min(before["valid_vertices"], after["valid_vertices"]) != REGION.width * REGION.height:
        raise ValueError("Unexpected hole in the development window")
    ref = read_xyz(folder / "reference") / 4
    local = crop(model.correction, ref)
    local.save(folder / "region-only.npz")
    meta = {
        "scan": "PHerc0332 20251211183505",
        "reference": "FR20 seed 1",
        "region": vars(REGION),
        "licence": "CC BY-NC 4.0, Scroll Prize, Inc. and contributors. See DATA-LICENSE.md.",
        "source_sha256": digest(source),
        "crop_sha256": digest(folder / "region-only.npz"),
        "before": before,
        "after": after,
    }
    dump(folder / "demo.json", meta)


def demo(folder, dest):
    meta = json.loads((folder / "demo.json").read_text(encoding="utf8"))
    path = folder / "region-only.npz"
    if digest(path) != meta["crop_sha256"]:
        raise ValueError("Unexpected demo correction")
    field = Correction.load(path)
    report = move_surface(folder / "reference", dest, field, level=0)
    ref = read_xyz(folder / "reference") / 4
    got = read_xyz(dest) / 4
    target = read_xyz(folder / "expected") / 4
    np.testing.assert_allclose(got, target, atol=0.001, rtol=0)
    np.testing.assert_allclose(field.apply(got), ref, atol=0.001, rtol=0)
    displacement = np.linalg.norm(got - ref, axis=-1)
    report.update(
        max_component_error_L2=float(np.max(np.abs(got - target))),
        median_displacement_L2=float(np.median(displacement)),
        max_displacement_L2=float(np.max(displacement)),
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--example", type=Path, default=EXAMPLE)
    p.add_argument("--out", type=Path, default=Path("runs/demo"))
    p.add_argument("--prepare", type=Path, help="full seed 1 correction to prepare a NEW example")
    p.add_argument("--data", type=Path, default=Path("data"))
    args = p.parse_args()
    if args.prepare:
        create(args.example, Dataset(args.data), args.prepare)
    print(json.dumps(demo(args.example, args.out), indent=2))
    print(f"Verified both directions. Corrected L0 mesh in {args.out}")


if __name__ == "__main__":
    main()
