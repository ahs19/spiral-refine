"""Plot two sections and the distribution of contact-affected atlas cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

INK = "#142f35"
SOFT = "#486165"
GRID = "#dce6e4"
WINDINGS = ("#00776c", "#843b9d")
RISK = "#b34f1c"


def base(ax, title):
    ax.set_title(title, loc="left", pad=9, weight="bold", fontsize=12.4, color=INK)
    ax.tick_params(axis="both", colors=SOFT, length=0, labelsize=10, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.6)
    for s in ax.spines.values():
        s.set_color(GRID)


def curves(ax, traces, after=False, zoom=False):
    if zoom:
        ax.set(xlim=(-4, 4), ylim=(-1.3, 1.3), xticks=[-4, -2, 0, 2, 4], yticks=[-1, 0, 1])
    else:
        ax.set(
            xlim=(-66, 66), ylim=(-29, 14), xticks=[-60, -30, 0, 30, 60], yticks=[-20, -10, 0, 10]
        )
    ax.set_aspect("equal", adjustable="box")
    for t, color in zip(traces, WINDINGS, strict=True):
        lines = [xy for _, keep, xy in t["segments"] if not after or keep]
        ax.add_collection(
            LineCollection(lines, colors=color, linewidths=2.2 if zoom else 1.75, capstyle="round")
        )
    if not after:
        if zoom:
            ax.scatter([0], [0], s=100, linewidth=1.3, edgecolor=INK, facecolor="none", zorder=3)
            ax.annotate(
                "Intersection",
                xy=(-0.14, 0.11),
                xytext=(-3.8, 0.68),
                fontsize=10,
                color=INK,
                arrowprops={"arrowstyle": "-", "lw": 0.8, "color": SOFT},
            )
        else:
            ax.add_patch(
                Rectangle(
                    (-4, -1.3), 8, 2.6, facecolor="none", edgecolor=INK, linewidth=1.15, zorder=3
                )
            )
            ax.annotate(
                "Inset",
                xy=(-4, 1.3),
                xytext=(-32, 6.1),
                color=INK,
                fontsize=10,
                arrowprops={"arrowstyle": "-", "lw": 0.8, "color": SOFT},
            )
    else:
        ax.text(0, 0, "Gap", fontsize=10, fontweight="bold", ha="center", color=SOFT)
    ax.set_xlabel("Local distance  /  L2 voxels", labelpad=4, color=SOFT)


def plot(results, out):
    def read(name):
        return json.loads((results / f"{name}.json").read_text())

    data, report = read("section"), read("atlas-combined")
    if data["archive_sha256"] != report["archive_sha256"]:
        raise ValueError("Section and contact test differ")
    counts = np.bincount([c // 1280 for _, c in report["quad_indices"]], minlength=19)
    if counts.sum() != report["affected_quads"] or len(counts) != 19:
        raise ValueError("Unexpected atlas counts")
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK}):
        fig = plt.figure(figsize=(12.5, 6.2), facecolor="white")
        for i, (title, after, zoom) in enumerate(
            [
                ("A    Original atlas", False, False),
                ("B    Same plane after masking", True, False),
                ("C    Inset at the original crossing", False, True),
            ]
        ):
            ax = fig.add_axes([0.058 + 0.5 * (i % 2), 0.568 - 0.447 * (i // 2), 0.417, 0.274])
            base(ax, title)
            curves(ax, data["traces"], after, zoom)
        for i, (t, color) in enumerate(zip(data["traces"], WINDINGS, strict=True)):
            fig.text(
                0.058 + 0.276 * i,
                0.953,
                f"Nominal turn {t['turn_centre']:.3f}",
                color=color,
                weight="bold",
                fontsize=12,
            )
        fig.text(
            0.975,
            0.953,
            "PHerc0332   /   seed 1   /   step 8",
            ha="right",
            color=SOFT,
            fontsize=10.5,
        )
        ax = fig.add_axes([0.558, 0.121, 0.417, 0.274])
        base(ax, "D    Cells in contact across the atlas")
        xs = np.arange(1, 20)
        ax.bar(xs, counts, width=0.7, color=RISK)
        ax.set(xlim=(0.2, 19.8), ylim=(0, 33), yticks=[0, 10, 20, 30], xticks=xs[::2])
        ax.set_xlabel("Tile number, outer to inner", labelpad=4, color=SOFT)
        ax.text(
            0.97,
            0.91,
            f"{counts.sum()} cells in {np.count_nonzero(counts)} tiles",
            ha="right",
            va="top",
            transform=ax.transAxes,
            weight="bold",
            color=INK,
            fontsize=10.2,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=190, metadata={"Software": "Spiral Refine"})
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results/contacts"))
    p.add_argument("--out", type=Path, default=Path("figures/contacts.png"))
    a = p.parse_args()
    plot(a.results, a.out)
