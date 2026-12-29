"""Compare two ways to correct one FR20 winding with the pinned Villa exporter.

Use the optional Villa environment and score inputs described in docs/villa.md.
This exercise stops at TIFXYZ, before any Lasagna service or flattening stage.
It uses the original model built from verified numerical tensors, without
deserialising the training checkpoint. No files in Villa are changed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from check_villa import FIELDS, original, villa_module
from prepare_villa import REV, verify

from spiral_refine.correction import Correction
from spiral_refine.data import Dataset
from spiral_refine.fr20 import Z_BEGIN, Z_END, digest
from spiral_refine.surface import check_source, move_surface, read_xyz
from spiral_refine.villa import VillaTransform


@torch.inference_mode()
def run(data, seed, correction_path, out):
    data.verify(["axis"])
    exporter = villa_module()
    verify(Path(exporter.__file__).resolve().parent)
    out.mkdir(exist_ok=False, parents=True)
    model = original(data, seed)
    field = Correction.load(correction_path)
    base = model.get_slice_to_spiral_transform()
    refined = VillaTransform(base, field, data.checkpoint(seed))
    save = exporter.save_combined_tifxyz
    raw = {}

    def export(arm, transform):
        # Supply the already built model and record the mask immediately
        # after Villa's height cut, before erosion and component selection.
        proxy = SimpleNamespace(
            get_slice_to_spiral_transform=lambda: transform,
            get_dr_per_winding=model.get_dr_per_winding,
        )

        def record(grids, *args, **kwargs):
            raw[arm] = ~np.all(grids[51] == -1, axis=-1)
            kwargs["source"] = (
                f"{arm.title()} PHerc0332 20251211183505 FR20 seed {seed} L2 via Villa"
            )
            return save(grids, *args, **kwargs)

        with (
            patch.object(exporter, "_build_model", return_value=proxy),
            patch.object(exporter, "save_combined_tifxyz", side_effect=record),
        ):
            return exporter._export_source_surface(
                {
                    "z_begin": Z_BEGIN,
                    "z_end": Z_END,
                    "preview_first_winding": 51,
                    "base_shape_zyx": [8398, 3941, 3941],
                },
                {**FIELDS, "shell_outer_winding_idx": 51, "step_size": 20},
                data.file("axis"),
                out / arm,
                device=torch.device("cpu"),
                voxel_size_um=9.596,
                chunk_size=16000,
            )

    ref = export("reference", base)
    direct = export("refined", refined)
    moved = out / "moved"
    move_surface(ref, moved, field, level=2, seed=seed)
    for surface in (direct, moved):
        meta = json.loads((surface / "meta.json").read_text(encoding="utf-8"))
        np.testing.assert_allclose(meta["scale"], [0.05, 0.05], atol=1e-8, rtol=0)
        try:
            check_source(meta, field, 2, seed)
        except ValueError as exc:
            if "already refined" not in str(exc):
                raise
        else:
            raise ValueError("Expected the mesh reader to reject a second correction")
    a, b, c = (read_xyz(p) for p in (ref, direct, moved))
    valid, x, y = (np.all(np.isfinite(v) & (v >= 0), axis=-1) for v in (a, b, c))
    np.testing.assert_array_equal(valid, y)
    common = x & y
    if common.sum() < 100000:
        raise ArithmeticError("Unexpectedly small common winding")
    delta = np.abs(b[common] - c[common])
    if delta.max() > 0.002:
        raise ArithmeticError("Coordinates disagree on the common support")
    stats = {
        "seed": seed,
        "villa": REV,
        "torch": str(torch.__version__),
        "correction_sha256": digest(correction_path),
        "winding": 51,
        "step_l2": 20,
        "grid_shape": list(x.shape),
        "height_mask_differences_before_cleanup": int(
            np.count_nonzero(raw["reference"] != raw["refined"])
        ),
        "valid_direct": int(x.sum()),
        "valid_moved": int(y.sum()),
        "valid_both": int(common.sum()),
        "different_mask_rows_columns": np.argwhere(x != y).tolist(),
        "max_abs_component_error_l2": float(delta.max()),
    }
    msg = json.dumps(stats, indent=2, allow_nan=False)
    (out / "comparison.json").write_text(msg + "\n", encoding="utf-8")
    print(msg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--seed", type=int, choices=(1, 2), required=True)
    p.add_argument("--correction", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Fresh destination directory")
    args = p.parse_args()
    run(Dataset(args.data), args.seed, args.correction, args.out)
