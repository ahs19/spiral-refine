"""Sample or correct TIFXYZ surfaces without an external mesher.

Follow the export orientation and metadata convention of ScrollPrize/villa
(tifxyz.py and surface_orientation.py). The catalogue gives no Z direction
for this scan. Exported columns progress from outside in, rows in increasing
spiral-space Z. A scan-space mesh uses (x,y,z) internally at L2.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

from .correction import Correction
from .data import Dataset
from .fr20 import CHECKPOINTS, Z_BEGIN, Z_END, read_axis

VOXEL_UM = 9.596
XYZ_SHAPE = (3941, 3941, 8398)


@dataclass(frozen=True)
class Window:
    """Centre turn and z plus integer pixel dimensions and spacing in L2.

    u is nominal arc distance on the ideal spiral, ds = 2*pi*r*dt,
    neglecting the small radial term. t is in turns, so r=dr*t.
    """

    turns: float
    z: float
    width: int
    height: int
    step: float = 1.0

    def spiral(self, dr: float, start=0, stop=None):
        if stop is None:
            stop = self.height
        if not (
            2 <= self.width <= 1_000_000
            and 2 <= self.height <= 1_000_000
            and 0 <= start < stop <= self.height
            and 0 < self.step <= 100
            and 0 < self.turns <= 75
            and np.isfinite(self.z)
            and 1 < dr < 100
        ):
            raise ValueError("Invalid spiral region or resolution")
        distance = (np.arange(self.width) - (self.width - 1) / 2) * self.step
        z = self.z + (np.arange(start, stop) - (self.height - 1) / 2) * self.step
        if z[0] < Z_BEGIN or z[-1] >= Z_END:
            raise ValueError("Requested rows fall outside the published fit")
        t2 = self.turns**2 - distance / (np.pi * dr)
        if t2[-1] <= 0:
            raise ValueError("Window would cross the spiral axis")
        t = np.sqrt(t2)
        phi = (2 * np.pi) * (t % 1.0)
        radius = dr * t
        return np.stack(
            np.broadcast_arrays(z[:, None], radius * np.sin(phi), radius * np.cos(phi)), axis=-1
        ).astype(np.float32)

    def sample(self, model):
        """Rows ascend in z. Columns descend in t."""
        if self.width * self.height > 40_000_000:
            raise ValueError("Export smaller adjacent panels, up to 40M vertices at a time.")
        result = np.empty((self.height, self.width, 3), np.float32)
        rows = max(1, 250000 // self.width)
        for i in range(0, self.height, rows):
            j = min(i + rows, self.height)
            result[i:j] = model.to_scan(self.spiral(model.dr, i, j))
        return result


class Shell:
    """Inset, star-shaped masked CT envelope from the published outer shell.

    This clips obvious empty margins. Membership does not establish the
    presence of papyrus or continuity of a particular sheet.
    """

    def __init__(self, data: Dataset):
        data.verify(["axis", "shell"])
        xyz = read_xyz(data.file("axis").parents[1] / "outer_shell")
        if xyz.shape != (386, 360, 3) or not np.all(
            xyz[..., 2] == 690 + 20 * np.arange(386)[:, None]
        ):
            raise ValueError("Unknown shell layout")
        self.centre = read_axis(data.file("axis"))
        centre = self.centre(np.clip(xyz[:, 0, 2], self.centre.x[0], self.centre.x[-1]))
        r = np.linalg.norm(xyz[..., :2] - centre[:, None], axis=-1)
        self.radii = np.c_[r, r[:, 0]]

    def valid(self, xyz, extra_inset=0):
        z = xyz[..., 2]
        delta = xyz[..., :2] - self.centre(np.clip(z, self.centre.x[0], self.centre.x[-1]))
        degrees = np.rad2deg(np.arctan2(delta[..., 1], delta[..., 0])) % 360
        radius = map_coordinates(self.radii, [(z - 690) / 20, degrees], order=1, mode="nearest")
        return (z >= 690) & (z <= 8390) & (np.linalg.norm(delta, axis=-1) + extra_inset < radius)


def read_xyz(path):
    """Read TIFXYZ coordinates, honouring an optional separate Villa vertex mask."""
    path = Path(path)
    xyz = np.stack([tifffile.imread(path / (a + ".tif")) for a in "xyz"], axis=-1).astype(
        np.float32
    )
    if xyz.ndim != 3 or min(xyz.shape[:2]) < 2:
        raise ValueError("Expected three 2D TIFFs of matching dimensions")
    file = path / "mask.tif"
    if file.is_file():
        mask = tifffile.imread(file)
        if mask.ndim == 3:
            mask = mask[..., 0]
        if mask.shape != xyz.shape[:2]:
            raise ValueError("mask.tif and mesh dimensions differ")
        xyz[mask == 0] = -1
    return xyz


def supported_quads(valid):
    return valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]


def geometry(xyz, valid):
    """Two-triangle area and local mesh diagnostics. No global topology claim."""
    ab = xyz[:-1, 1:] - xyz[:-1, :-1]
    ac = xyz[1:, :-1] - xyz[:-1, :-1]
    db = xyz[:-1, 1:] - xyz[1:, 1:]
    dc = xyz[1:, :-1] - xyz[1:, 1:]
    c1 = np.cross(ab, ac)
    c2 = np.cross(dc, db)
    ok = supported_quads(valid)
    area = (np.linalg.norm(c1, axis=-1) + np.linalg.norm(c2, axis=-1)) * 0.5
    folded = np.sum(c1 * c2, axis=-1) <= 0
    return {
        "valid_vertices": int(valid.sum()),
        "vertices": int(valid.size),
        "valid_quads": int(ok.sum()),
        "opposing_triangle_normals": int((ok & folded).sum()),
        "triangle_area_cm2": float(area[ok].sum(dtype=np.float64) * VOXEL_UM**2 / 1.0e8),
    }


def write_surface(dest, xyz, step, source, *, valid=None, level=0, orientation=None):
    """Write a new directory of float32 TIFs. Input XYZ and step are always L2.

    The reported metadata area matches the nominal spacing convention in
    villa. The returned triangle area is separate. Only use these numbers to
    describe a sampled mesh, never to count verified readable text.
    """
    if level not in (0, 2) or not np.isfinite(step) or step <= 0:
        raise ValueError("Expected L0 or L2 and a positive step")
    xyz = np.asarray(xyz, np.float32)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or min(xyz.shape[:2]) < 2:
        raise ValueError("Expected an H x W x 3 scan-space grid")
    mask = np.all((xyz >= 0) & (xyz < XYZ_SHAPE), axis=2)
    if valid is not None:
        if np.shape(valid) != mask.shape:
            raise ValueError("Mask shape differs from mesh")
        mask &= valid
    if not supported_quads(mask).any():
        raise ValueError("No valid faces in requested surface")
    report = geometry(xyz, mask)
    factor = 4 if level == 0 else 1
    p = np.where(mask[..., None], xyz * factor, np.float32(-1))
    scale = 1.0 / (step * factor)
    box = [p[mask].min(axis=0).tolist(), p[mask].max(axis=0).tolist()]
    nominal = report["valid_quads"] * step**2
    meta = {
        "scale": [scale, scale],
        "bbox": box,
        "area_vx2": nominal * factor**2,
        "area_cm2": nominal * VOXEL_UM**2 / 1.0e8,
        "format": "tifxyz",
        "type": "seg",
        "uuid": str(uuid4()),
        "source": str(source),
        "spiral_refine_level": level,
    }
    if orientation is not None:
        meta["grid_orientation"] = orientation
    path = Path(dest)
    path.mkdir(parents=True, exist_ok=False)
    for j, axis in enumerate("xyz"):
        tifffile.imwrite(
            path / (axis + ".tif"), p[..., j], metadata=None, photometric="minisblack"
        )
    (path / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    return {**report, "nominal_cm2": meta["area_cm2"], "level": level}


def export_window(dest, model, window: Window, shell: Shell, level=0):
    xyz = window.sample(model)
    name = "Refined" if hasattr(model, "correction") else "Reference"
    attribution = f"{name} PHerc0332 20251211183505 FR20 seed {model.seed} L{level}. {window}"
    return write_surface(
        dest,
        xyz,
        window.step,
        attribution,
        level=level,
        valid=shell.valid(xyz),
        orientation={"z_direction_is_top_to_bottom": None},
    )


def check_source(meta, correction, level, seed=None):
    """Reject known conflicts. Generic TIFXYZ has no standard checkpoint field."""
    source = str(meta.get("source", ""))
    if re.search(r"\b(refined|spatial correction)\b", source, re.IGNORECASE):
        raise ValueError("This mesh is already refined. Start from a reference export.")
    declared = meta.get("spiral_refine_level")
    if (declared is not None and declared != level) or any(
        int(tag) != level for tag in re.findall(r"\bL([0-9]+)\b", source)
    ):
        raise ValueError("Mesh coordinate level conflicts with the requested level.")
    if (
        re.search(r"\bNTW\b", source, re.IGNORECASE)
        or any(tag != "0332" for tag in re.findall(r"\bPHerc(\d+)\b", source, re.IGNORECASE))
        or any(id_ != "20251211183505" for id_ in re.findall(r"\b(20\d{12})\b", source))
    ):
        raise ValueError("Expected a PHerc0332 20251211183505 FR20 reference.")
    tags = {int(tag) for tag in re.findall(r"\bFR20 seed (\d+)\b", source, re.IGNORECASE)}
    if seed is not None:
        tags.add(seed)
    if correction.source_sha256:
        if not tags:
            raise ValueError("Unknown checkpoint. Verify the reference mesh, then give --seed.")
        if len(tags) != 1 or CHECKPOINTS.get(next(iter(tags))) != correction.source_sha256:
            raise ValueError("FR20 seed and correction do not match.")


def move_surface(src, dest, correction: Correction, *, level: int, seed=None):
    """Move a rectangular TIFXYZ mesh from the matching FR20 base into the scan.

    Only geometry, nominal scale and orientation are transferred. Any existing
    render or annotation still refers to the old mesh and is left untouched.
    """
    if level not in (0, 2):
        raise ValueError("Specify coordinate level 0 or 2")
    meta = json.loads((Path(src) / "meta.json").read_text())
    check_source(meta, correction, level, seed)
    scales = meta.get("scale")
    if (
        meta.get("format") != "tifxyz"
        or not isinstance(scales, list)
        or len(scales) != 2
        or not all(type(s) in (float, int) and 0 < s < np.inf for s in scales)
        or not np.isclose(*scales, rtol=1e-6, atol=0)
    ):
        raise ValueError("Only isotropic TIFXYZ grids with positive scale are supported.")
    scale = 4 if level == 0 else 1
    xyz = read_xyz(src)
    mask = np.all(np.isfinite(xyz) & (xyz >= 0), axis=-1)
    if np.any(xyz[mask] / scale >= XYZ_SHAPE):
        raise ValueError("Reference mesh lies outside the scan. Check the coordinate level.")
    xyz[mask] = correction.apply(xyz[mask] / scale, inverse=True)
    step = 1.0 / (scale * meta["scale"][0])
    return write_surface(
        dest,
        xyz,
        step,
        "PHerc0332 spatial correction " + correction.source_sha256,
        valid=mask,
        level=level,
        orientation=meta.get("grid_orientation"),
    )
