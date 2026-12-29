"""Sparse, public CT access for the PHerc0332 comparison figures only.

Read only chunks intersecting trilinear samples. Zarr V2, uncompressed
128-cubes of uint8 in ZYX. Missing keys are permitted only when the bucket
explicitly reports NoSuchKey, for which the store specifies a zero fill.
"""

from __future__ import annotations

import hashlib
import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from .data import _session

URL = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc0332/volumes/20251211183505-2.399um-0.2m-78keV-masked.zarr/2/"
)
CHUNK = 128
SHAPE = (8398, 3941, 3941)


def surface_normals(xyz):
    dy, dx = np.gradient(xyz, axis=(0, 1))
    n = np.cross(dx, dy)
    return n / np.maximum(1.0e-10, np.linalg.norm(n, axis=-1, keepdims=True))


def section_frame(base_xyz, width=721, height=241):
    """An in-plane rotation only. Both contours use this one physical XY section."""
    h, w = base_xyz.shape[:2]
    if min(h, w) < 3:
        raise ValueError("Need at least 3x3 samples")
    i, j = h // 2, w // 2
    b = min(j, w - 1 - j, 96)
    direction = base_xyz[i, j + b, :2] - base_xyz[i, j - b, :2]
    norm = np.linalg.norm(direction)
    if norm < 0.01:
        raise ValueError("Undefined local section direction")
    dx, dy = direction / norm
    y, x = np.mgrid[:height, :width].astype(np.float32)
    y -= height // 2
    x -= width // 2
    centre = base_xyz[i, j]
    return np.stack(
        (
            centre[0] + x * dx - y * dy,
            centre[1] + x * dy + y * dx,
            np.full_like(x, np.rint(centre[2])),
        ),
        axis=-1,
    )


def _intersections(points, margin, chunk):
    """Chunk IDs covering a box of radius margin about each requested sample."""
    xyz = np.asarray(points).reshape(-1, 3)
    if not np.isfinite(xyz).all():
        raise ValueError("Nonfinite image location")
    zyx = xyz[:, ::-1]
    low = np.floor(zyx.min(axis=0) - margin).astype(int)
    high = np.ceil(zyx.max(axis=0) + margin).astype(int) + 1
    if (low < 0).any() or (high > SHAPE).any() or np.prod((high - low).astype(float)) > 600e6:
        raise ValueError("CT crop outside the scan or too large")
    # The Cartesian product of per-axis end points covers a whole box
    # when 2*margin+2 does not exceed the chunk length.
    if margin < 0 or 2 * margin + 2 > chunk:
        raise ValueError("Padding too large")
    ijk0 = np.floor(zyx - margin).astype(np.int32) // chunk
    ijk1 = np.ceil(zyx + margin).astype(np.int32) // chunk
    size = (high - 1) // chunk + 1
    touched = np.zeros(tuple(size), bool)
    for i, j, k in itertools.product((ijk0, ijk1), repeat=3):
        touched[i[:, 0], j[:, 1], k[:, 2]] = True
    ids = {tuple(x.tolist()) for x in np.argwhere(touched)}
    return low, high, ids


class CT:
    def __init__(self, cache, workers=3, offline=False):
        if not 1 <= workers <= 6:
            raise ValueError("Choose between 1 and 6 download workers.")
        self.root = Path(cache)
        self.workers = workers
        self.offline = offline
        self.manifest = {}

    def _chunk(self, key):
        name = "/".join(map(str, key))
        path = self.root / name
        if path.exists():
            raw = path.read_bytes()
        else:
            if self.offline:
                raise FileNotFoundError(f"Missing CT chunk {name}")
            with _session().get(URL + name, timeout=(15, 90)) as r:
                if r.status_code == 404 and b"NoSuchKey" in r.content:
                    raw = b""
                else:
                    r.raise_for_status()
                    raw = r.content
                    if len(raw) != CHUNK**3:
                        raise OSError(f"Incomplete CT chunk {name}")
                    etag = r.headers.get("ETag", "").strip('"').lower()
                    # The public store uses single-part ETags. Compare as a transport check.
                    if (
                        len(etag) == 32
                        and hashlib.md5(raw, usedforsecurity=False).hexdigest() != etag
                    ):
                        raise OSError(f"CT transfer failed the ETag check for {name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".partial")
            partial.write_bytes(raw)
            os.replace(partial, path)
        if len(raw) not in (0, CHUNK**3):
            raise ValueError(f"Corrupt cached CT chunk {path}")
        sha = hashlib.sha256(raw).hexdigest()
        sidecar = path.with_suffix(".sha256")
        if sidecar.exists() and sidecar.read_text(encoding="ascii").strip() != sha:
            raise ValueError(f"Cached CT digest mismatch at {path}")
        if not sidecar.exists() and not self.offline:
            sidecar.write_text(sha, encoding="ascii")
        self.manifest[name] = sha
        return raw

    def box(self, xyz, padding):
        lo, hi, ids = _intersections(xyz, padding, CHUNK)
        data = np.zeros(tuple(hi - lo), np.uint8)

        def load(key):
            raw = self._chunk(key)
            if not raw:
                return
            block = np.frombuffer(raw, dtype=np.uint8).reshape((CHUNK,) * 3)
            start = np.array(key) * CHUNK
            a = np.maximum(lo, start)
            b = np.minimum(hi, start + CHUNK)

            def roi(o):
                return tuple(slice(i, j) for i, j in zip(a - o, b - o, strict=True))

            data[roi(lo)] = block[roi(start)]

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            list(pool.map(load, sorted(ids)))
        return data, lo

    @staticmethod
    def sample(box, xyz):
        image, lo = box
        ijk = np.moveaxis(xyz[..., ::-1] - lo, -1, 0)
        if (
            np.any(ijk < 0)
            or (np.max(ijk.reshape(3, -1), axis=1) > np.asarray(image.shape) - 1).any()
        ):
            raise ValueError("Sample outside requested box")
        return map_coordinates(image, ijk, order=1, output=np.float32)

    def slab(self, base, refined, depths=(-1, 0, 1)):
        # The maximum measured component displacement bounds the box, even
        # where the surface curves or crosses a Zarr chunk boundary.
        shift = np.max(np.abs(refined - base))
        pad = int(np.ceil(shift + np.max(np.abs(depths)))) + 1
        box = self.box(base, pad)

        def render(xyz):
            n = surface_normals(xyz)
            return np.stack([self.sample(box, xyz + n * d) for d in depths])

        return render(base), render(refined)
