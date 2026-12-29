"""Draw scientific plates from archived counts and measured CT data.

Use --strip and --plane for the CT plates. These inputs can be regenerated or
read from the strip asset. No synthesis, inpainting or per-arm contrast stretch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

INK = "#132f36"
MUTED = "#415c62"
GREEN = "#00695d"
GOLD = "#944b10"
TEAL = "#2bead3"
AMBER = "#ffc45f"
BG = "#f8f8f5"
CREDIT = "PHerc0332   /   Scan 20251211183505   /   Vesuvius Challenge, Scroll Prize, Inc. and contributors   /   Derived data, CC BY-NC 4.0"


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def label(fig, x, y, s, size=11, color=INK, bold=False, align="left"):
    fig.text(
        x,
        y,
        s,
        fontsize=size,
        color=color,
        ha=align,
        va="top",
        fontweight="bold" if bold else "normal",
    )


def webp(fig, path, quality=91):
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    Image.fromarray(a).save(path, quality=quality, method=4)
    plt.close(fig)


def chart(folder, out):
    raw = read(folder / "compared.json")
    fig = plt.figure(figsize=(13.6, 7.25), dpi=155, facecolor=BG)
    label(
        fig, 0.04, 0.949, "How consistently does a traced line follow one winding?", 20, INK, True
    )
    label(
        fig,
        0.04,
        0.875,
        "Change from FR20, in percentage points. Each estimate pairs the two models on the same observations and averages the seeds.",
        12,
        MUTED,
    )
    rows = [
        ("Within ¼ turn · all 51", raw["f025"]),
        ("Within ¼ turn · reserved 28", raw["held"]["f025"]),
        ("Within ½ turn · all 51", raw["f05"]),
        ("Passing area · 597 patches", raw["held_patches"]),
        ("Winding error · 22 fibres", raw["held_off"]),
    ]
    ax = fig.add_axes([0.254, 0.485, 0.45, 0.304], facecolor="none")
    ax.set_xlim(-2, 9)
    ax.set_ylim(-0.55, 4.55)
    ax.set_xticks([-2, 0, 2, 4, 6, 8])
    ax.set_yticks([])
    ax.grid(axis="x", lw=0.6, color="#cddad5")
    ax.axvline(0, color=MUTED, lw=1.15)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="x", length=0, colors=MUTED, labelsize=11, pad=6)
    for i, (name, r) in enumerate(rows):
        y = 4 - i
        lo, hi = r["ci90"]
        avg = r["mean"]
        c = GOLD if lo <= 0 <= hi else GREEN
        ax.plot([lo, hi], [y, y], lw=3.3, c=c, solid_capstyle="round")
        ax.scatter([avg], [y], s=94, c=c, edgecolor=BG, linewidth=1.4, zorder=4)
        f = 0.485 + (y + 0.55) / 5.1 * 0.304 + 0.014
        label(fig, 0.04, f, name, 11.3, INK)
        label(fig, 0.785, f, f"{avg:+.2f}", 11.4, c, True, "right")
        label(fig, 0.956, f, f"{lo:+.2f}  to  {hi:+.2f}", 11.4, MUTED, False, "right")
    label(fig, 0.785, 0.815, "Mean", 10, MUTED, True, "right")
    label(fig, 0.956, 0.815, "90% interval", 10, MUTED, True, "right")
    label(fig, 0.04, 0.396, "Each of the 51 lines", 14, INK, True)
    label(fig, 0.235, 0.39, "Quarter-turn gain by mean trace height", 11, MUTED)
    label(fig, 0.855, 0.39, "●  Seed 1", 11, GREEN, True, "right")
    label(fig, 0.95, 0.39, "×  Seed 2", 11, GOLD, True, "right")
    ax = fig.add_axes([0.08, 0.134, 0.872, 0.205], facecolor="none")
    ax.spines[:].set_visible(False)
    ax.axvspan(2900, 3540, color="#dfece8")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.tick_params(colors=MUTED, length=0, labelsize=10, pad=6)
    for i in (1, 2):
        a, b = [
            read(folder / f"seed{i}_{arm}.json")["lines"]["per_line"]
            for arm in ("reference", "refined")
        ]
        x = [r["mean_z"] for r in a]
        y = [
            100 * (s["n025"] / s["scored"] - r["n025"] / r["scored"])
            for r, s in zip(a, b, strict=True)
        ]
        ax.scatter(
            x,
            y,
            marker="o" if i == 1 else "x",
            s=32 if i == 1 else 25,
            color=GREEN if i == 1 else GOLD,
            lw=1.25,
        )
        if i == 1:
            k = np.argmin(y)
            ax.annotate(
                a[k]["seq"],
                (x[k], y[k]),
                xytext=(x[k] - 100, -3.9),
                ha="right",
                color=GOLD,
                fontsize=10,
                arrowprops={"arrowstyle": "-", "color": GOLD},
            )
    ax.set_xticks([1900, 2300, 2700, 3100, 3500, 3900, 4300])
    ax.set_yticks([-4, 0, 4, 8, 12])
    ax.set_ylim(-5, max(12.5, ax.get_ylim()[1]))
    ax.text(3220, -4.1, "Development", ha="center", fontsize=10, color=MUTED)
    label(
        fig,
        0.04,
        0.062,
        "Height in L2 voxels. Shading marks the 23 development lines. Lower is better only for fibre error. Intervals use 4,000 paired resamples.",
        10,
        MUTED,
    )
    fig.savefig(out / "effects.png", facecolor=BG, metadata={"Software": "Spiral Refine"})
    plt.close(fig)


def show(ax, im):
    ax.imshow(im, cmap="gray", interpolation="bilinear", vmin=0, vmax=255)
    ax.set_axis_off()


def intensity(path):
    raw = np.asarray(Image.open(path), np.float32)
    return np.clip(np.rint((raw - 35) * 255 / 147), 0, 255).astype(np.uint8)


def turn(folder, out):
    info = read(folder / "strip.json")
    fig = plt.figure(figsize=(14, 9.25), dpi=130, facecolor=BG)
    label(fig, 0.031, 0.97, "One complete turn through the scan", 20, INK, True)
    label(
        fig,
        0.031,
        0.918,
        "Seed 1   /   6,209 × 1,537 nominal samples   /   Spiral z 2412 to 3948   /   Columns run from turn 52 towards turn 51",
        11,
        MUTED,
    )
    h = 0.938 * 14 / 9.25 * 1537 / 6209
    for i, (key, title, color) in enumerate(
        [("reference", "Published FR20", GOLD), ("refined", "Spiral Refine", GREEN)]
    ):
        top = 0.85 - 0.412 * i
        label(fig, 0.031, top + 0.036, title, 12, color, True)
        for s in info["sections"]:
            x = 0.031 + 0.938 * (s["column"] + 0.5) / 6209
            label(fig, x, top - 0.006 - h, f"{s['station']:02d}", 9.5, MUTED, True, "center")
        ax = fig.add_axes([0.031, top - h, 0.938, h])
        show(ax, intensity(folder / (key + ".png")))
        for s in info["sections"]:
            ax.plot([s["column"]] * 2, [1510, 1536], lw=1.7, color="white")
    label(
        fig,
        0.031,
        0.035,
        "Stations 01 to 12   /   Same three-sample CT window, 35 to 182   /   PHerc0332, Scroll Prize, Inc. and contributors   /   CC BY-NC 4.0",
        9.2,
        MUTED,
    )
    webp(fig, out / "turn.webp", 89)


def xy(folder, out):
    info = read(folder / "plane.json")
    im = intensity(folder / "scan.png")
    fig = plt.figure(figsize=(14, 8.2), dpi=130, facecolor=BG)
    label(fig, 0.03, 0.965, "Both surfaces in one unrotated XY slice", 20, INK, True)
    label(
        fig,
        0.03,
        0.902,
        "Scan z 3180   /   Each curve joins one intersection per column. The two ends of a curve lie on adjacent windings.",
        11,
        MUTED,
    )
    for i, (arm, title, color) in enumerate(
        [("reference", "Published FR20", AMBER), ("refined", "Spiral Refine", TEAL)]
    ):
        x = 0.03 + i * 0.476
        label(fig, x, 0.834, title, 12, GOLD if i == 0 else GREEN, True)
        h = 0.464 * 14 / 8.2 * im.shape[0] / im.shape[1]
        ax = fig.add_axes([x, 0.795 - h, 0.464, h])
        show(ax, im)
        line = np.asarray(info[arm]["xy"]) - [info["x"][0], info["y"][0]]
        ax.plot(*line.T, c="black", lw=2.5)
        ax.plot(*line.T, c=color, lw=1.25)
        ax.plot([80, 80 + 5000 / info["L2_micrometres"]], [2072] * 2, c="white", lw=2)
        ax.text(80, 2015, "5 mm", color="white", fontsize=9)
        ax.set(xlim=(-0.5, im.shape[1] - 0.5), ylim=(im.shape[0] - 0.5, -0.5))
    label(
        fig,
        0.03,
        0.135,
        "The changes are small at this scale. Zoom in with the offline viewer to compare each contour against the underlying CT.",
        11,
        INK,
    )
    label(
        fig,
        0.03,
        0.091,
        "The line follows the model. A continuous intersection cannot establish physical sheet identity.",
        10,
        MUTED,
    )
    label(fig, 0.03, 0.046, CREDIT, 8.7, MUTED)
    webp(fig, out / "xy-turn.webp", 93)


def stations(folder, out, first):
    info = read(folder / "strip.json")
    fig = plt.figure(figsize=(13.5, 13.1), dpi=132, facecolor=BG)
    label(
        fig,
        0.03,
        0.975,
        f"XY cross-sections   /   {first + 1:02d} to {first + 6:02d}",
        19,
        INK,
        True,
    )
    label(
        fig,
        0.03,
        0.93,
        "Above each surface pair, both contours share a scan plane. Gold marks FR20 and teal marks the refinement. Bars show 1 mm.",
        11,
        MUTED,
    )
    crops = {k: Image.fromarray(intensity(folder / f"{k}.png")) for k in ("reference", "refined")}
    for i, s in enumerate(info["sections"][first : first + 6]):
        top = 0.852 - 0.285 * (i // 2)
        x = 0.03 + 0.478 * (i % 2)
        title = f"Station {s['station']:02d}    /    turn {s['turns']:.3f}    /    scan z {s['centre_xyz'][2]:.0f}"
        label(fig, x, top + 0.028, title, 11, INK, True)
        for k, arm in enumerate(("reference", "refined")):
            im = np.asarray(Image.open(folder / f"xy-{s['station']:02d}-{arm}.webp"))
            # Use the complete 721-voxel-wide field in each view.
            w = 0.216
            h = w * 13.5 / 13.1 * im.shape[0] / im.shape[1]
            ax = fig.add_axes([x + 0.222 * k, top - h, w, h])
            show(ax, im)
            surf = crops[arm]
            left = min(max(0, s["column"] - 360), surf.width - 721)
            patch = surf.crop((left, 544, left + 721, 993))
            ax = fig.add_axes(
                [
                    x + 0.222 * k,
                    top - h - 0.007 - w * 13.5 / 13.1 * 449 / 721,
                    w,
                    w * 13.5 / 13.1 * 449 / 721,
                ]
            )
            show(ax, np.asarray(patch))
    label(fig, 0.03, 0.027, CREDIT, 8.2, MUTED)
    webp(fig, out / f"stations-{first + 1:02d}-{first + 6:02d}.webp", 86)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results/scores"))
    p.add_argument("--strip", type=Path)
    p.add_argument("--plane", type=Path)
    p.add_argument("--out", type=Path, default=Path("figures"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    chart(a.results, a.out)
    if a.strip:
        turn(a.strip, a.out)
        stations(a.strip, a.out, 0)
        stations(a.strip, a.out, 6)
    if a.plane:
        xy(a.plane, a.out)
