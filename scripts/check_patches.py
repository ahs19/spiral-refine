"""Optional independent check with Villa's native packed patch evaluator.

Requires a trusted Villa 0bddf2757 spiral-fitting/ on PYTHONPATH, including
vc_spiral.spiral_sampling built from its unmodified cpp/spiral_sampling.cpp.
Unused fitting and visualisation imports are replaced with failing sentinels.
Neither winding targets nor patch satisfaction use this package's scorer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from spiral_refine.benchmark import dump
from spiral_refine.correction import Correction
from spiral_refine.data import Dataset
from spiral_refine.fr20 import Z_BEGIN, Z_END, digest
from spiral_refine.villa import VillaTransform

FILES = {
    "satisfaction_metrics.py": "2885e4f8545f11294bbcd2193c967432cb044f84e4e7345b9b74138cef9fcc96",
    "spiral_helpers.py": "97340034227cf72a85606816f7c7e3eaed97c3453fa77deb5a3378465b6adc5d",
    "spiral_sampling.py": "341acdbfacebf68658ac1af39df8130db948a8919551dfb677b15323fe9f6c43",
    "cpp/spiral_sampling.cpp": "ade3f4dc42c4f72d86fc4b7341b04fd100b1b319c44a2d0c19b7c11178e61299",
}


def unused(*a, **kw):
    raise RuntimeError("Unexpected use of training or visualisation dependency")


def tools():
    from check_villa import villa_module

    # Imports for unrelated features of the training service are optional.
    root = Path(villa_module().__file__).resolve().parent
    for f, h in FILES.items():
        if digest(root / f) != h:
            raise ValueError(f"Upstream source mismatch at {f}. Use the pinned files with LF.")
    stubs = {
        "tracks": SimpleNamespace(get_track_satisfied_counts_in_chunks=unused),
        "visualization": SimpleNamespace(save_overlay=unused),
        "fit_session": SimpleNamespace(fit_level_scale=unused),
    }
    with patch.dict(sys.modules, stubs):
        import satisfaction_metrics as sat
        from spiral_helpers import erode_patch_valid_region
        from tifxyz import load_tifxyz

        native = sat.load_spiral_sampling()
        if native is None or not hasattr(native, "PatchSatisfactionAtlas"):
            raise ImportError("Build the Villa spiral_sampling extension first.")
        return sat, load_tifxyz, erode_patch_valid_region


def conservative(a, b):
    """Penalise any new hit with a different target, allowing an angular seam."""
    old, t0, u = a
    new, t1, v = b
    both = (u >= 0) & (v >= 0)
    seam = np.rint((t0.astype(float) - t1.astype(float)) / (2 * np.pi)).astype(int)
    same = both & (u + seam == v)
    return {
        "quads": len(u),
        "target_defined_both": int(both.sum()),
        "changed_after_seam_alignment": int((both & ~same).sum()),
        "newly_satisfied": int((new & ~old).sum()),
        "lost_satisfaction": int((old & ~new).sum()),
        "refined_hits_with_same_target": int((new & same).sum()),
        "penalised_change_pp": float(100 * ((new & same).mean() - old.mean())),
    }


def check(ds, seed, source, out, archive=None):
    import torch
    from check_villa import original

    ds.verify(["axis", "patches", "patch-metadata"])
    sat, read, erode = tools()
    (manifest,) = [p for p in ds.group("patches") if p.suffix == ".json"]
    areas = json.loads(manifest.read_text())["patches"]
    names = sorted(areas)
    patches = []
    for name in names:
        mesh = read(str(ds.patch_dir(name)))
        if not erode(mesh, 1) or not np.isclose(float(mesh.area), areas[name], rtol=1e-6):
            raise ValueError(f"Unexpected eroded area for {name}")
        patches.append(mesh)
    if len(names) != 597 or sum(areas.values()) != 418437 * 400:
        raise ValueError("Unexpected frozen patch set")
    with torch.inference_mode():
        model = original(ds, seed)
        dr = model.get_dr_per_winding()
        t = model.get_slice_to_spiral_transform()
        corrected = VillaTransform(t, Correction.load(source), ds.checkpoint(seed))
        atlas = sat._ListPatchAtlas(patches, torch.device("cpu"))
        report = {
            "seed": seed,
            "torch": str(torch.__version__),
            "upstream": FILES,
            "correction_sha256": digest(source),
            "thresholds": sat.metrics_config,
            "names": names,
            "patches": len(names),
        }
        states = []
        for arm, transform in (("reference", t), ("refined", corrected)):
            print("Villa packed patch evaluator", seed, arm, flush=True)
            evaluation = sat.evaluate_patch_satisfaction_packed(
                transform, dr, patches, atlas, Z_BEGIN, Z_END, include_splicing=False
            )
            prof = evaluation.profiles["strict"]
            wanted = np.array([areas[name] for name in names])
            np.testing.assert_allclose(prof.total_areas.numpy(), wanted, rtol=1e-6)
            offsets = evaluation.patch_offsets.numpy()
            np.testing.assert_array_equal(np.diff(offsets) * 400, wanted)
            hits = prof.packed_satisfied_quads.numpy().astype(bool)
            counts = np.add.reduceat(hits.astype(int), offsets[:-1])
            np.testing.assert_allclose(prof.satisfied_areas.numpy(), 400 * counts, rtol=1e-6)
            item = {
                "quads": len(hits),
                "satisfied": int(hits.sum()),
                "fraction": float(hits.mean()),
                "per_patch_hits": counts.tolist(),
                "passed_95pct": int(prof.satisfied_patches.sum()),
                "boundary_passed_90pct": int(prof.boundary_satisfied_patches.sum()),
            }
            if archive:
                file = archive / f"seed{seed}_{arm}.json"
                previous = json.loads(file.read_text())
                if previous["correction_sha256"] != (
                    report["correction_sha256"] if arm == "refined" else None
                ):
                    raise ValueError("Reference report for a different correction")
                lookup = {r["name"]: r for r in previous["patches"]["per_patch"]}
                np.testing.assert_array_equal(
                    [lookup[n]["quads"] for n in names], np.diff(offsets)
                )
                diff = counts - np.array([lookup[n]["satisfied"] for n in names])
                item["vs_villa_transform_with_package_scoring"] = {
                    "patches_differing": int(np.count_nonzero(diff)),
                    "net_hits": int(diff.sum()),
                    "largest_abs_difference": int(np.abs(diff).max()),
                }
            report[arm] = item
            print({k: v for k, v in item.items() if k != "per_patch_hits"}, flush=True)
            states.append(
                (
                    hits,
                    evaluation.center_theta.numpy().copy(),
                    evaluation.target_winding_indices.numpy().copy(),
                )
            )
            del evaluation, prof
        report["sensitivity"] = conservative(*states)
        print(report["sensitivity"])
    dump(out / f"patches{seed}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--seed", type=int, choices=[1, 2], required=True)
    p.add_argument("--correction", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/diagnostics"))
    p.add_argument("--archive", type=Path, help="matched reports from check_villa.py")
    args = p.parse_args()
    check(Dataset(args.data), args.seed, args.correction, args.out, args.archive)
