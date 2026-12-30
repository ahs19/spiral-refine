"""Draw the two longest-run intervals on trace 001051 at full strength, seed 1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK = "#152f42"
GOLD = "#a65913"
HALF = "#665398"
FULL = "#00796c"
SHADE = "#e1ebf2"
RULE = "#cdd9e1"


def draw(folder, out):
    data = json.loads((folder / "diagnostics1.json").read_bytes())
    case = max(
        data["lines"], key=lambda r: r["full"]["0.5"]["points"] - r["reference"]["0.5"]["points"]
    )
    if case["seq"] != "001051" or len(case["intervals"]) != 2:
        raise ValueError("The selected case differs from the archived test")
    parts = case["intervals"]
    widths = [row["arc_mm"][-1] - row["arc_mm"][0] for row in parts]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11.4,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(11.7, 5.90),
        sharex="col",
        sharey="row",
        gridspec_kw={"width_ratios": widths},
    )
    fig.subplots_adjust(left=0.119, right=0.982, bottom=0.158, top=0.79, wspace=0.085, hspace=0.18)
    styles = [
        ("reference", "FR20", GOLD, "-"),
        ("half", "Half", HALF, (0, (3, 1.6))),
        ("full", "Full", FULL, "-"),
    ]
    for col, part in enumerate(parts):
        x = part["arc_mm"]
        lo = part["start"] - part["offset"]
        hi = part["stop"] - part["offset"] - 1
        for row, key in enumerate(("centred", "fixed_projection_um")):
            ax = axes[row, col]
            ax.set_axisbelow(True)
            ax.axvspan(x[lo], x[hi], facecolor=SHADE, edgecolor="none", zorder=0)
            ax.grid(axis="y", color=RULE, linewidth=0.65, zorder=1)
            for arm, _, colour, ls in styles:
                ax.plot(x, part[arm][key], color=colour, linewidth=1.56, ls=ls, zorder=3)
            ax.set_xlim(x[0], x[-1])
            ax.tick_params(axis="both", length=0, pad=5)
            for spine in ("bottom", "left"):
                ax.spines[spine].set_color(RULE)
            if row == 0:
                ax.set_ylim(-1.38, 0.34)
                ax.set_yticks([-1.0, -0.5, 0])
                ax.axhline(-0.5, color=INK, ls=(0, (2, 2)), lw=1.05)
            else:
                ax.set_ylim(-4, 236)
                ax.set_yticks([0, 100, 200])
        axes[0, col].set_title(
            f"Interval {col + 1}    /    {part['length_mm']:.2f} mm",
            loc="left",
            fontsize=12.5,
            fontweight="bold",
            color=INK,
            pad=10,
        )
    axes[0, 0].set_ylabel("Centred residual\n(turns)", labelpad=9)
    axes[1, 0].set_ylabel("Projection error\n(µm)", labelpad=9)
    fig.text(0.553, 0.038, "Distance along the hand trace (mm)", ha="center", fontsize=12)
    handles = [Line2D([0], [0], color=c, ls=ls, lw=2.3, label=name) for _, name, c, ls in styles]
    handles += [
        Patch(facecolor=SHADE, label="Flagged at full strength"),
        Line2D([0], [0], color=INK, ls=(0, (2, 2)), lw=1.2, label="−0.5 turn"),
    ]
    fig.legend(
        handles=handles,
        ncol=5,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.531, 0.993),
        handlelength=2.25,
        handletextpad=0.55,
        columnspacing=1.7,
        fontsize=11.6,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=160, facecolor="white", metadata={"Software": "Spiral Refine"})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diagnostics", type=Path, default=Path("results/strength"))
    p.add_argument("--out", type=Path, default=Path("figures/strength.png"))
    args = p.parse_args()
    draw(args.diagnostics, args.out)
