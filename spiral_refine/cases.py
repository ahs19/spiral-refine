"""Opposite extremes of the step-size change on hand-traced lines.

Show the strongest decrease and strongest increase from audit.py among
commonly eligible edges exceeding half a turn in either result. The
selection is deliberately extreme. Use the complete counts for inference.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import dump
from .correction import Correction, Refined
from .ct import CT
from .data import Dataset
from .fr20 import FR20, TWO_PI, winding
from .gallery import grayscale, intercept
from .metrics import load_lines


def plane(xyz, edge):
    """Use local XY direction along the trace, fixed for both models."""
    centre = xyz[edge : edge + 2].mean(axis=0)
    centre[2] = np.rint(centre[2])
    j = min(edge + 5, len(xyz) - 1)
    i = max(0, edge - 4)
    u = (xyz[j] - xyz[i])[:2]
    if np.linalg.norm(u) < 0.01:
        raise ValueError("Undefined XY direction")
    u = u / np.linalg.norm(u)
    rotation = np.array([u, [-u[1], u[0]]])
    # Four output samples per native voxel only interpolate the CT and
    # contours. They do not increase the physical resolution.
    y, x = np.mgrid[-144:145, -256:257] / 4
    frame = np.stack([x, y], axis=-1) @ rotation
    section = np.zeros((*x.shape, 3), np.float32)
    section[..., :2] = frame
    section += centre
    dots = (xyz[edge : edge + 2, :2] - centre[:2]) @ rotation.T
    return section, dots, u


def residual(sp, dr):
    angle = np.arctan2(sp[:, 1], sp[:, 2]) % TWO_PI
    h = (np.linalg.norm(sp[:, 1:], axis=1) - np.unwrap(angle) / TWO_PI * dr) / dr
    return h - np.median(h)


def panel(record, xyz, model, reader):
    edge = record["edge"]
    if not 0 <= edge < len(xyz) - 1:
        raise ValueError("Unknown edge")
    np.testing.assert_allclose(xyz[edge], record["xyz0"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(xyz[edge + 1], record["xyz1"], rtol=0, atol=1e-5)
    section, dots, u = plane(xyz, edge)
    image = reader.sample(reader.box(section, 1), section)
    m = (model.base, model)
    sp = [arm.to_spiral(xyz) for arm in m]
    errors = [residual(s, model.dr) for s in sp]
    for v, name in zip(errors, ("reference", "refined"), strict=True):
        if abs(abs(v[edge + 1] - v[edge]) - record[name]) > 1e-4:
            raise ValueError("Inconsistent jump, verify the audit and input correction.")
    sel = slice(max(edge - 9, 0), min(edge + 11, len(xyz)))
    # Choose one integer winding for the pair from the local reference
    # intercept on the trace. Use the same integer and branch in both panels.
    q, t = winding(sp[0], model.dr)
    origin = float(t[edge])
    k = int(np.rint(np.median((q + np.rint(t - origin))[sel])))
    lines = [intercept(arm, section, k + origin) for arm in m]
    info = {
        **record,
        "centre_xyz": section[144, 256].tolist(),
        "x_direction": u.tolist(),
        "projected_dots": dots.tolist(),
        "dot_z_offsets": (xyz[edge : edge + 2, 2] - section[144, 256, 2]).tolist(),
        "local_winding": k,
        "azimuth_turn": origin,
        "first_point": sel.start,
        "reference_residual": errors[0][sel].tolist(),
        "refined_residual": errors[1][sel].tolist(),
    }
    return info, image, lines


def draw(path, cases):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects

    ink = "#162d31"
    minor = "#43595d"
    shades = ("#a4540c", "#007669")
    bright = ("#ffc55a", "#27ead5")
    fig = plt.figure(figsize=(13.6, 9.6), dpi=140, facecolor="#f7f7f3")

    def label(x, y, s, size=11, weight="normal", color=ink):
        fig.text(x, y, s, fontsize=size, weight=weight, color=color, va="top", ha="left")

    label(0.04, 0.965, "PHerc0332   /   20251211183505   /   FR20 seed 1", 10.3, "bold", shades[1])
    label(0.04, 0.920, "Where the measured step shrank and where it grew", 21, "bold")
    label(
        0.04,
        0.866,
        "Largest changes among the edges above half a turn in either result. Each pair shows one XY slice with a fixed winding label.",
        11,
        "normal",
        minor,
    )
    for i, (info, image, contours) in enumerate(cases):
        left = 0.04 + 0.475 * i
        heading = ("Largest decrease", "Largest increase")[i]
        value = f"{info['reference']:.3f} to {info['refined']:.3f} turns"
        label(left, 0.798, f"{heading}   /   {value}", 13, "bold")
        seq, edge = info["seq"], info["edge"]
        z = int(info["centre_xyz"][2])
        label(
            left,
            0.757,
            f"Trace {seq}   ·   edge {edge}   ·   scan z = {z}   ·   local winding {info['local_winding']}",
            9.7,
            color=minor,
        )
        for j, name in enumerate(("Published FR20", "Refined surface")):
            x = left + 0.224 * j
            label(x, 0.705, name, 10, "bold", shades[j])
            ax = fig.add_axes([x, 0.492, 0.216, 0.186])
            ax.imshow(grayscale(image), cmap="gray", vmin=0, vmax=255, interpolation="bilinear")
            ax.set_axis_off()
            for color, width in [("#071011", 2.5), (bright[j], 1.25)]:
                ax.contour(
                    contours[j], levels=[info["local_winding"]], colors=[color], linewidths=width
                )
            p = np.array(info["projected_dots"]) * 4 + [256, 144]
            for size, width, color in [(7, 2.6, "#001111"), (7, 1.1, "white")]:
                ax.plot(*p.T, ls="none", marker="o", ms=size, mew=width, mfc="none", mec=color)
            for color, width in [("black", 3.5), ("white", 1.8)]:
                ax.plot(
                    [22, 22 + 4 * 200 / 9.596], [263] * 2, c=color, lw=width, solid_capstyle="butt"
                )
            txt = ax.text(22, 250, "0.2 mm", fontsize=7, color="white")
            txt.set_path_effects([patheffects.withStroke(linewidth=2, foreground="#121d20")])
            ax.set(xlim=(-0.5, 512.5), ylim=(288.5, -0.5))
        ax = fig.add_axes([left + 0.044, 0.214, 0.391, 0.232], facecolor="#f7f7f3")
        ax.axvspan(-0.5, 0.5, color="#dfded2", zorder=0)
        ax.axhline(0, lw=0.8, color="#899594")
        for j, name in enumerate(("reference", "refined")):
            trace = info[name + "_residual"]
            x = np.arange(len(trace)) + info["first_point"] - edge - 0.5
            ax.plot(x, trace, "o-", color=shades[j], lw=1.65, ms=3.2)
        ax.spines[["top", "right"]].set_visible(False)
        for s in ("bottom", "left"):
            ax.spines[s].set_color("#a3b2af")
        ax.tick_params(axis="both", colors=minor, labelsize=8)
        ax.grid(axis="y", color="#dce4e3", alpha=0.85)
        ax.set_ylabel("Centred error (turns)", fontsize=9, color=minor)
        ax.set_xlabel("Sample steps from selected edge", fontsize=9, color=minor)
        ax.set_xticks([-8, -4, 0, 4, 8])
    label(
        0.04,
        0.124,
        "White circles project the two sampled points onto the nearest XY section. The plots use their original 3D positions and each line’s full median.",
        9.8,
        color=minor,
    )
    label(
        0.04,
        0.092,
        "The shaded interval is the measured step. A smaller step indicates local smoothness. It cannot establish absolute sheet identity.",
        9.8,
        color=minor,
    )
    label(
        0.04,
        0.045,
        "Vesuvius Challenge   /   Scroll Prize, Inc. and contributors   /   CC BY-NC 4.0   /   Derived from the public CT, traces and fits",
        8.6,
        color=minor,
    )
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--audit", type=Path, default=Path("runs/scores/audit1.json"))
    p.add_argument("--ct-cache", type=Path, default=Path("data/ct"))
    p.add_argument("--offline", action="store_true")
    p.add_argument("--correction", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/figures"))
    args = p.parse_args()
    info = json.loads(args.audit.read_text())
    if info["seed"] != 1:
        raise ValueError("These examples use seed 1")
    d = Dataset(args.data)
    d.verify(["lines"])
    lines = dict(load_lines(d))
    model = Refined(FR20(d.checkpoint(1), d.file("axis")), Correction.load(args.correction))
    reader = CT(args.ct_cache, offline=args.offline)
    cases = []
    for key in ("largest_decrease", "largest_increase"):
        row = info["trace"][key]
        cases.append(panel(row, lines[row["seq"]], model, reader))
    args.out.mkdir(exist_ok=True, parents=True)
    draw(args.out / "cases.png", cases)
    dump(
        args.out / "cases.json",
        {"examples": [c[0] for c in cases], "chunks": dict(sorted(reader.manifest.items()))},
    )


if __name__ == "__main__":
    main()
