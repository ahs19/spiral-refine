"""Compare two locally resampled fits against the same unaltered CT plane."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from mesh import hashes, load_mesh
from PIL import Image
from plane import SECTION
from run import SCALE, sha256
from section import cut

from spiral_refine.surface import supported_quads


def segments(grid, info):
    origin = np.array(info["centre_xyz_L2"])
    axis = np.array(info["plane_normal_xyz"])
    basis = np.array(info["in_plane_axes_xyz"])
    cells = supported_quads(grid[..., 0] >= 0)
    p = grid.astype(np.float64) / (4 * SCALE)
    q = np.stack([p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]], axis=2)[cells]
    tris = q[:, [(0, 1, 2), (3, 2, 1)], :].reshape(-1, 3, 3)
    h = (tris - origin) @ axis
    result = []
    for t in tris[(h.min(axis=1) <= 0) & (h.max(axis=1) >= 0)]:
        s = cut(t, origin, axis)
        if s is not None:
            result.append((s - origin) @ basis.T)
    return result


def prepare(ct, folder):
    plane = json.loads((ct / "oblique.json").read_bytes())
    doc = json.loads((folder / "windows.json").read_bytes())
    info = json.loads(SECTION.read_bytes())
    if plane["sha256"] != sha256(ct / "oblique.png"):
        raise ValueError("Mismatched scan image")
    if (
        info["centre_xyz_L2"] != plane["origin_xyz"]
        or info["in_plane_axes_xyz"] != plane["basis_xyz"]
    ):
        raise ValueError("Section changed")
    if doc["input_atlas_sha256"] != info["archive_sha256"]:
        raise ValueError("Wrong atlas")
    data = np.array(Image.open(ct / "oblique.png"))
    extent = plane["edges_left_right_bottom_top"]
    cuts = [[], [[s for _, _, s in t["segments"]] for t in info["traces"]]]
    for name in ("reference", "refined"):
        pair = []
        for row, t in zip(doc[name]["windows"], info["traces"], strict=True):
            path = folder / row["name"]
            if row["cell"] != t["cell"] or hashes(path) != row["sha256"]:
                raise ValueError("Different window or files")
            _, p = load_mesh(path, 0)
            pair.append(segments(p, info))
        cuts.append(pair)
    return data, extent, cuts


def plot(ct, folder, out):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    data, extent, traces = prepare(ct, folder)
    labels = [
        "A    CT alone",
        "B    Corrected atlas before masking  /  step 8",
        "C    FR20  /  step 1",
        "D    Spiral Refine  /  step 1",
    ]
    colors = ["#32edc8", "#ff99fc"]
    fig = plt.figure(figsize=(12.6, 6.65), facecolor="white")
    for i, (name, pair) in enumerate(zip(labels, traces, strict=True)):
        ax = fig.add_axes([0.026 + 0.49 * (i % 2), 0.563 - 0.421 * (i // 2), 0.458, 0.366])
        ax.imshow(
            data,
            origin="upper",
            extent=extent,
            cmap="gray",
            vmin=35,
            vmax=182,
            interpolation="nearest",
        )
        ax.set_title(name, loc="left", weight="bold", color="#142f35", fontsize=12.2, pad=7)
        for lines, color in zip(pair, colors):
            for c, lw in [("#10151e", 2.55), (color, 1.26)]:
                ax.add_collection(LineCollection(lines, colors=c, linewidths=lw, capstyle="round"))
        ax.set(xlim=extent[:2], ylim=extent[2:])
        ax.set_axis_off()
        if i == 0:
            pos = -67
            ax.plot(
                [pos, pos + 100 / 9.596], [-32, -32], color="white", lw=2.3, solid_capstyle="butt"
            )
            ax.text(pos, -29.7, "100 µm", color="white", fontsize=9.4, weight="bold")
        if i == 1:
            ax.scatter([0], [0], s=95, facecolor="none", edgecolor="white", lw=1.05, zorder=5)
    fig.add_artist(
        Line2D([0.03, 0.058], [0.085, 0.085], lw=4, color="#00967e", transform=fig.transFigure)
    )
    fig.add_artist(
        Line2D([0.27, 0.298], [0.085, 0.085], lw=4, color="#b74fb4", transform=fig.transFigure)
    )
    fig.text(0.068, 0.077, "Outer window, turn 53.720", fontsize=10.5, color="#142f35")
    fig.text(0.308, 0.077, "Inner window, turn 52.721", fontsize=10.5, color="#142f35")
    fig.text(
        0.975,
        0.077,
        "Oblique section   /   PHerc0332   /   seed 1",
        fontsize=10.5,
        color="#486165",
        ha="right",
    )
    fig.text(
        0.026,
        0.024,
        "All panels use the same CT plane and 35 to 182 intensity window. The circle marks the original crossing. Steps are in L2 voxels.",
        fontsize=10.25,
        color="#486165",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=190, metadata={"Software": "Spiral Refine"})
    plt.close(fig)
    print("Segments per window", [[len(v) for v in row] for row in traces])
    x = round(-extent[0] * data.shape[1] / (extent[1] - extent[0]))
    y = round(extent[3] * data.shape[0] / (extent[3] - extent[2]))
    print("Four nearest display samples", data[y - 1 : y + 1, x - 1 : x + 1].tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", type=Path, default=Path("examples/crossing"))
    p.add_argument("--ct", type=Path, default=Path("examples/crossing"))
    p.add_argument("--out", type=Path, default=Path("figures/crossing.png"))
    a = p.parse_args()
    plot(a.ct, a.windows, a.out)
