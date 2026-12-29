"""Sample the oblique CT section perpendicular to a reported mesh crossing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from run import sha256

from spiral_refine.ct import CT, URL

SECTION = Path("results/contacts/section.json")
# Coordinates in the orthonormal basis of the plane. The pixels oversample
# the trilinear CT by four for display. The true input spacing is one voxel.
EXTENT = (-72, 72, -36, 24)
PIXELS_PER_VOXEL = 4


def sampling(info):
    left, right, bottom, top = EXTENT
    u, v = np.array(info["in_plane_axes_xyz"])
    centre = np.array(info["centre_xyz_L2"])
    n = PIXELS_PER_VOXEL
    y, x = np.mgrid[bottom * n : top * n, left * n : right * n].astype(float)
    return centre + ((x[..., None] + 0.5) * u + (y[..., None] + 0.5) * v) / n


def extract(cache, out, offline):
    info = json.loads(SECTION.read_bytes())
    coords = sampling(info)
    ct = CT(cache, workers=2, offline=offline)
    pixels = ct.sample(ct.box(coords, 1), coords)
    data = np.rint(pixels).astype(np.uint8)
    if not data.any():
        raise ValueError("Empty scan section")
    out.mkdir(parents=True, exist_ok=False)
    target = out / "oblique.png"
    Image.fromarray(data[::-1]).save(target)
    doc = {
        "scan": "PHerc0332 20251211183505",
        "level": 2,
        "origin_xyz": info["centre_xyz_L2"],
        "basis_xyz": info["in_plane_axes_xyz"],
        "edges_left_right_bottom_top": EXTENT,
        "pixels_per_voxel": PIXELS_PER_VOXEL,
        "source": URL,
        "chunks": dict(sorted(ct.manifest.items())),
        "sha256": sha256(target),
    }
    (out / "oblique.json").write_bytes(
        (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode()
    )
    print("CT section", data.shape, len(ct.manifest), "chunks", doc["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data/ct"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    extract(a.cache, a.out, a.offline)
