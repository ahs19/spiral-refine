"""Matched X-ray images, XY intersections and measurements for the release.

All ten regions use reference spiral coordinates fixed before evaluating full
corrections. One pilot was already viewed. Geometry and CT intensity here
are descriptive: there is no independent sheet label for every pixel.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .benchmark import dump
from .correction import Correction, Refined
from .ct import CT, section_frame
from .data import Dataset
from .fr20 import FR20, winding
from .surface import Window, geometry

PLAN = (
    (13.12, 1510),
    (30.37, 2270),
    (47.62, 3030),
    (51.745, 3180),
    (19.87, 3790),
    (36.12, 4550),
    (53.37, 5310),
    (25.62, 6070),
    (42.87, 6830),
    (12.37, 7590),
)
DEPTHS = (-6, -4, -2, -1, 0, 1, 2, 4, 6)


def intercept(model, xyz, turns):
    q, t = winding(model.to_spiral(xyz), model.dr)
    delta = t - turns % 1.0
    lifted = q + np.rint(delta)
    # The other branch is not part of this window. Never draw a false line
    # across the discontinuity at the opposite azimuth.
    lifted[np.abs(delta - np.rint(delta)) > 0.47] = np.nan
    return lifted


def _surface_stats(grid, values):
    g = geometry(grid, np.ones(grid.shape[:2], bool))
    g["intensity_profile"] = [float(v) for v in values.mean(axis=(1, 2), dtype=np.float64)]
    g["three_sample_mean"] = float(np.mean(g["intensity_profile"][3:6]))
    return g


def measure(index, model, reader, baseline=None):
    turn, z = PLAN[index]
    region = Window(turn, z, 721, 449)
    if baseline is None:
        baseline = region.sample(model.base)
    moved = model.correction.apply(baseline, inverse=True)
    if moved.shape != (449, 721, 3):
        raise ValueError("Wrong reference window")
    slices = reader.slab(baseline, moved, DEPTHS)
    section = section_frame(baseline, width=721, height=289)
    scan = reader.sample(reader.box(section, 1), section)
    contours = (intercept(model.base, section, turn), intercept(model, section, turn))
    u = section[144, -1] - section[144, 0]
    dv = np.linalg.norm(moved - baseline, axis=-1)
    back = model.correction.apply(moved[::8, ::8])
    record = {
        "region": index + 1,
        "turns": turn,
        "spiral_z": z,
        "centre_xyz": section[144, 360].tolist(),
        "section_direction": (u / np.linalg.norm(u)).tolist(),
        "depths": list(DEPTHS),
        "baseline": _surface_stats(baseline, slices[0]),
        "refined": _surface_stats(moved, slices[1]),
        "displacement_p50_p95_max": np.percentile(dv, [50, 95, 100]).tolist(),
        "roundtrip_max_abs": float(np.abs(back - baseline[::8, ::8]).max()),
    }
    surface = [s[3:6].mean(axis=0) for s in slices]
    return record, surface, scan, contours


def grayscale(values):
    """Fixed linear window of 35..182 for every region and both arms."""
    return np.clip(np.rint((values - 35.0) * (255.0 / 147.0)), 0, 255).astype(np.uint8)


def draw(path, record, surfaces, scan, contours):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from PIL import Image

    idx = record["region"]
    turn = record["turns"]
    z = record["spiral_z"]
    cx, cy, cz = record["centre_xyz"]
    dx, dy, _ = record["section_direction"]
    angle = np.degrees(np.arctan2(dy, dx))
    fg = "#1a2d30"
    sub = "#42585a"
    fig = plt.figure(figsize=(14.4, 10.9), dpi=125, facecolor="#f7f7f3")

    def caption(x, y, s, size, color=fg, weight="normal", align="left"):
        fig.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            va="top",
            ha=align,
            fontfamily="DejaVu Sans",
            fontweight=weight,
        )

    caption(0.034, 0.97, "PHerc0332   /   20251211183505   /   L2 CT", 10.5, "#116855", "bold")
    extra = "    ·    pilot region" if idx == 4 else ""
    caption(0.966, 0.97, f"Region {idx:02d} of 10{extra}", 10.5, sub, "normal", "right")
    caption(0.034, 0.929, f"Winding {int(turn)} at spiral z = {z}", 21, fg, "bold")
    caption(
        0.034,
        0.882,
        f"Same ideal patch, centred at turn {turn:.3f}. The top images average three CT samples across the surface. Both use the same contrast.",
        11,
        sub,
    )
    for j, name in enumerate(("Published FR20", "Refined surface")):
        x = 0.034 + 0.472 * j
        width = 0.46
        caption(x, 0.833, name, 13.4, fg, "bold")
        y = 0.799
        shade = ["#fbc25e", "#25ead3"][j]
        for k, a in enumerate((surfaces[j], scan)):
            h, w = a.shape
            height = width * 14.4 / 10.9 * h / w
            if k:
                caption(
                    x, y - 0.017, f"XY cross-section   /   scan z = {int(cz)}", 10.6, fg, "bold"
                )
                y -= 0.046
            ax = fig.add_axes([x, y - height, width, height])
            ax.imshow(grayscale(a), vmin=0, vmax=255, cmap="gray", interpolation="bilinear")
            ax.set_axis_off()
            ax.set(xlim=(-0.5, w - 0.5), ylim=(h - 0.5, -0.5))
            if k:
                ax.contour(contours[j], levels=[int(turn)], colors=["#071011"], linewidths=2.55)
                ax.contour(contours[j], levels=[int(turn)], colors=[shade], linewidths=1.18)
            length = 1000 / 9.596
            ax.plot(
                [20, 20 + length], [h - 21, h - 21], color="black", lw=4.2, solid_capstyle="butt"
            )
            ax.plot(
                [20, 20 + length], [h - 21, h - 21], color="white", lw=2, solid_capstyle="butt"
            )
            label = ax.text(
                20, h - 30, "1 mm" if k else "1 mm nominal", color="white", fontsize=8.4
            )
            label.set_path_effects([patheffects.withStroke(linewidth=2.4, foreground="#121d20")])
            y -= height
    caption(
        0.034,
        y - 0.017,
        f"Both lines intersect the same XY slice. Image centre (x, y) = ({cx:.1f}, {cy:.1f}). The horizontal direction is {angle:+.1f}° from +x towards +y.",
        10,
        sub,
    )
    caption(
        0.034,
        y - 0.047,
        "The surface grid has nominal spacing of 9.596 µm. Local stretching changes the physical scale. A visible line does not certify sheet identity.",
        9.6,
        sub,
    )
    caption(
        0.034,
        0.035,
        "Vesuvius Challenge   /   Scroll Prize, Inc. and contributors   /   CC BY-NC 4.0   /   FR20 seed 1   /   Derived from the public CT and fitted surfaces",
        8.4,
        sub,
    )
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    Image.fromarray(rgb).save(path, quality=93, method=5)
    plt.close(fig)


def single(out, index, model, reader, baseline=None, raw=False):
    from PIL import Image

    record, surfaces, scan, contours = measure(index, model, reader, baseline)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"region-{index + 1:02d}"
    draw(out / (name + ".webp"), record, surfaces, scan, contours)
    if raw:
        for j, im in enumerate((*surfaces, scan)):
            suffix = ("reference", "refined", "xy")[j]
            Image.fromarray(np.clip(np.rint(im), 0, 255).astype(np.uint8)).save(
                out / f"{name}-{suffix}.png"
            )
    dump(out / (name + ".json"), record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--ct-cache", type=Path, default=Path("data/ct"))
    p.add_argument("--offline", action="store_true")
    p.add_argument("--correction", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/figures"))
    p.add_argument(
        "--regions",
        nargs="+",
        type=int,
        choices=range(1, len(PLAN) + 1),
        default=list(range(1, len(PLAN) + 1)),
    )
    p.add_argument("--raw", action="store_true", help="also save unwindowed 8-bit PNGs")
    args = p.parse_args()
    d = Dataset(args.data)
    ref = FR20(d.checkpoint(1), d.file("axis"))
    model = Refined(ref, Correction.load(args.correction))
    ct = CT(args.ct_cache, offline=args.offline)
    reports = []
    for k in args.regions:
        print(f"Measuring region {k} of {len(PLAN)}", flush=True)
        reports.append(single(args.out, k - 1, model, ct, raw=args.raw))
    dump(args.out / "regions.json", reports)
    dump(args.out / "ct-chunks.json", dict(sorted(ct.manifest.items())))


if __name__ == "__main__":
    main()
