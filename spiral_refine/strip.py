"""Follow one turn continuously on PHerc0332, with twelve matched sections.

This visual extension was planned after the primary numbers were available.
It expands the pilot height to a 6,209 x 1,537 grid without selecting
individual subregions by improvement. The image is an intensity sampling
of a model surface. Neither sheet identity nor writing is verified here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import dump
from .correction import Correction, Refined
from .ct import CT, section_frame
from .data import Dataset
from .fr20 import FR20, digest
from .gallery import grayscale, intercept
from .surface import VOXEL_UM, Shell, Window, write_surface

REGION = Window(float(np.sqrt((51**2 + 52**2) / 2)), 3180, 6209, 1537)
N_SECTIONS = 12


def locations(width=REGION.width):
    """Centres of equal intervals rounded to the nearest 8th vertex."""
    cells = width - 1
    return np.rint(cells * (np.arange(N_SECTIONS) + 0.5) / (8 * N_SECTIONS)).astype(int) * 8


def reference_grid(folder, base, progress=print):
    """Resume only the fixed seed 1 strip and only at a complete row."""
    folder = Path(folder) / f"strip_v1_{base.sha256[:12]}"
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "grid.npy"
    count = folder / "grid.count"
    shape = (REGION.height, REGION.width, 3)
    start = int(count.read_text()) if count.exists() else 0
    if start:
        grid = np.load(saved, mmap_mode="r+")
        if grid.shape != shape or grid.dtype != np.float32 or not 0 < start <= shape[0]:
            raise ValueError("Invalid strip work data")
    else:
        grid = np.lib.format.open_memmap(saved, mode="w+", dtype="f4", shape=shape)
    for i in range(start, REGION.height, 32):
        j = min(i + 32, REGION.height)
        grid[i:j] = base.to_scan(REGION.spiral(base.dr, i, j))
        if j % 128 == 0 or j == REGION.height:
            grid.flush()
            count.write_text(str(j))
            progress(f"Reference rows {j}/{REGION.height}.")
    return grid


def tiles(h, w, dy=256, dx=512):
    """Every interior tile carries one extra row and column per neighbour.

    Compute surface normals on these expanded tiles, then discard the
    overlap, so no one-sided derivative is taken at an interior seam.
    """
    for a in range(0, h, dy):
        for b in range(0, w, dx):
            c, d = min(a + dy, h), min(b + dx, w)
            i, j = max(0, a - 1), max(0, b - 1)
            read = np.s_[i : min(c + 1, h), j : min(d + 1, w)]
            keep = np.s_[a - i : c - i, b - j : d - j]
            write = np.s_[a:c, b:d]
            yield read, keep, write


def render(model, grid, ct, shell, progress=print):
    h, w = grid.shape[:2]
    refmask = np.zeros((h, w), bool)
    newmask = np.zeros_like(refmask)
    moved = np.empty_like(grid, subok=False)
    before = np.zeros((h, w), np.uint8)
    after = np.zeros_like(before)
    change = np.zeros((h, w), np.float32)
    sums = np.zeros((2, 3), np.float64)
    blocks = list(tiles(h, w))
    for n, (read, keep, write) in enumerate(blocks):
        base = grid[read]
        out = model.correction.apply(base, inverse=True)
        moved[write] = out[keep]
        refmask[write] = shell.valid(base[keep])
        newmask[write] = shell.valid(out[keep])
        change[write] = np.linalg.norm(base[keep] - out[keep], axis=-1)
        old, new = ct.slab(base, out)
        inside = refmask[write] & newmask[write]
        for arm, values in enumerate((old, new)):
            sums[arm] += values[(slice(None), *keep)][:, inside].sum(axis=1, dtype=np.float64)
        before[write] = np.rint(old.mean(axis=0)[keep]).astype(np.uint8)
        after[write] = np.rint(new.mean(axis=0)[keep]).astype(np.uint8)
        if (n + 1) % 8 == 0 or n + 1 == len(blocks):
            progress(f"Sampled {n + 1}/{len(blocks)} surface tiles.")
    count = int((refmask & newmask).sum())
    if count == 0:
        raise ValueError("No common surface to compare")
    return moved, (refmask, newmask), (before, after), change, sums / count


def cross_section(grid, j):
    y = grid.shape[0] // 2
    return section_frame(grid[y - 1 : y + 2, j - 96 : j + 97], 721, 289)


def sections(folder, model, grid, ct):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    columns = locations(grid.shape[1])
    records = []
    for n, j in enumerate(columns):
        slab = cross_section(grid, j)
        image = ct.sample(ct.box(slab, 1), slab)
        turn = np.sqrt(REGION.turns**2 - (j - (REGION.width - 1) / 2) / (np.pi * model.dr))
        data = {
            "station": n + 1,
            "column": int(j),
            "turns": float(turn),
            "centre_xyz": slab[144, 360].tolist(),
            "right_direction": ((slab[144, -1] - slab[144, 0]) / 720).tolist(),
        }
        records.append(data)
        for name, arm, color in (
            ("reference", model.base, "#ffc45f"),
            ("refined", model, "#28ead7"),
        ):
            contours = intercept(arm, slab, turn)
            fig = plt.figure(figsize=(7.21, 2.89), dpi=150)
            ax = fig.add_axes([0, 0, 1, 1])
            ax.imshow(grayscale(image), interpolation="bilinear", cmap="gray", vmin=0, vmax=255)
            ax.set(xlim=(-0.5, 720.5), ylim=(288.5, -0.5))
            ax.set_axis_off()
            for shade, width in [("black", 2.4), (color, 1.0)]:
                ax.contour(contours, levels=[int(turn)], colors=[shade], linewidths=width)
            for shade, width in [("black", 3.4), ("white", 1.8)]:
                ax.plot(
                    [22, 22 + 1000 / VOXEL_UM], [269] * 2, lw=width, c=shade, solid_capstyle="butt"
                )
            ax.text(
                22,
                258,
                "1 mm",
                fontsize=7.5,
                color="white",
                bbox={"facecolor": "black", "pad": 1, "linewidth": 0},
            )
            fig.canvas.draw()
            rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
            Image.fromarray(rgb).save(folder / f"xy-{n + 1:02d}-{name}.webp", quality=97, method=4)
            plt.close(fig)
    return records


def strip(folder, work, model, shell, ct, progress=print):
    from PIL import Image

    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "strip.json").exists():
        raise FileExistsError("Choose a fresh output folder.")
    grid = reference_grid(work, model.base, progress)
    xyz, masks, values, magnitudes, profiles = render(model, grid, ct, shell, progress)
    common = masks[0] & masks[1]
    result = {
        "scan": "PHerc0332 20251211183505",
        "seed": model.seed,
        "window": vars(REGION),
        "outer_to_inner_turns": np.sqrt(
            REGION.turns**2 - np.array([-1.0, 1.0]) * (REGION.width - 1) / (2 * np.pi * model.dr)
        ).tolist(),
        "L2_micrometres": VOXEL_UM,
        "common_mask_count": int(common.sum()),
        "profile_depths_L2": [-1, 0, 1],
        "displacement_median_p95_max": np.percentile(magnitudes[common], [50, 95, 100]).tolist(),
        "nominal_step_um": VOXEL_UM,
        "licence": "Vesuvius Challenge, Scroll Prize, Inc. and contributors, CC BY-NC 4.0. Derived CT and geometry.",
    }
    for name, surface, mask, im in zip(
        ("reference", "refined"), (grid, xyz), masks, values, strict=True
    ):
        Image.fromarray(np.where(common, im, 0).astype(np.uint8)).save(folder / f"{name}.png")
        Image.fromarray(np.where(common, grayscale(im), 0).astype(np.uint8)).save(
            folder / f"{name}.webp", quality=95, method=4
        )
        result[name] = {
            "inside_shell": int(mask.sum()),
            "normal_profile_common": profiles[int(name == "refined")].tolist(),
            "mean_intensity_common": float(im[common].mean()),
            "mesh_stride": 4,
        }
    Image.fromarray(common).save(folder / "common-mask.png")
    Image.fromarray(np.clip(np.rint(magnitudes * 1000), 0, 65535).astype(np.uint16)).save(
        folder / "displacement.png"
    )
    result["sections"] = sections(folder, model, grid, ct)
    # Compact four-voxel grid for direct use in Villa. The display above
    # samples the underlying fitted surface at every nominal L2 voxel.
    for name, surface, mask in zip(("reference", "refined"), (grid, xyz), masks, strict=True):
        result[name]["mesh"] = write_surface(
            folder / f"{name}.tifxyz",
            surface[::4, ::4],
            4,
            f"PHerc0332 20251211183505 FR20 seed 1 {name} strip L0",
            valid=mask[::4, ::4],
            level=0,
            orientation={"z_direction_is_top_to_bottom": None},
        )
    dump(folder / "ct-chunks.json", dict(sorted(ct.manifest.items())))
    result["sha256"] = {
        p.relative_to(folder).as_posix(): digest(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }
    dump(folder / "strip.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--ct-cache", type=Path, default=Path("data/ct"))
    p.add_argument("--offline", action="store_true")
    p.add_argument("--work", type=Path, default=Path("runs/cache"))
    p.add_argument("--out", type=Path, default=Path("runs/strip"))
    p.add_argument("--correction", type=Path, required=True)
    p.add_argument("--geometry-only", action="store_true", help="prepare the reference cache only")
    args = p.parse_args()
    d = Dataset(args.data)
    base = FR20(d.checkpoint(1), d.file("axis"))
    if args.geometry_only:
        reference_grid(args.work, base)
        return
    ct = CT(args.ct_cache, offline=args.offline)
    model = Refined(base, Correction.load(args.correction))
    result = strip(args.out, args.work, model, Shell(d), ct)
    print(
        json.dumps({k: v for k, v in result.items() if k not in ("sha256", "sections")}, indent=2)
    )


if __name__ == "__main__":
    main()
