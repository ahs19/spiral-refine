"""A reversible spatial correction, independent of the original fitting software.

A positive-time step maps measured scan XYZ to the coordinate system in which
the base spiral was fit. To move the base mesh into the scan, use negative time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from scipy.ndimage import spline_filter

try:
    from . import _native as _flow
except ImportError:
    from . import portable as _flow

from .fr20 import CHECKPOINTS, FR20, points3

FORMAT = "spiral-refine/velocity/1"
ORIGIN = (382, 638, 510)
SHAPE = (1009, 353, 417)
STEP = 8


@dataclass(frozen=True)
class Correction:
    """Uniform cubic B-spline coefficients stored in 1/16 L2 voxel units.

    Coefficients outside the lattice are zero. In the infinity norm each
    component's three partial derivatives are bounded by 16 / spacing.
    ceil(48 / spacing) substeps bound the implicit contraction by 1/2.
    """

    coefficients: np.ndarray
    origin: tuple[float, float, float]
    spacing: float
    source_sha256: str = ""

    def __post_init__(self):
        c = self.coefficients
        if c.ndim != 4 or c.shape[-1] != 3 or min(c.shape) < 1 or c.dtype != np.int8:
            raise ValueError("Expected non-empty int8 coefficients shaped (Z,Y,X,3).")
        if not c.flags.c_contiguous:
            raise ValueError("Coefficients must be C-contiguous.")
        if len(self.origin) != 3 or not np.isfinite(self.origin).all():
            raise ValueError("The XYZ origin must be finite.")
        if not 1.0 <= self.spacing <= 10000.0:
            raise ValueError("Knot spacing must be between 1 and 10000 voxels.")
        if self.source_sha256 and (
            len(self.source_sha256) != 64
            or not all(ch in "0123456789abcdef" for ch in self.source_sha256)
        ):
            raise ValueError("Expected a lower-case SHA-256 digest.")

    @classmethod
    def from_velocity(cls, velocity, origin, spacing, source_sha256=""):
        """Interpolate samples in (Z,Y,X,3) order, then bound and quantise the coefficients."""
        v = np.asarray(velocity)
        if v.ndim != 4 or v.shape[-1] != 3 or not np.isfinite(v).all():
            raise ValueError("Expected a finite vector field shaped (Z,Y,X,3).")
        coeff = np.empty(v.shape, dtype=np.int8)
        for j in range(3):
            raw = spline_filter(v[..., j], order=3, output=np.float32, mode="nearest")
            coeff[..., j] = np.clip(np.rint(raw * 16), -127, 127).astype(np.int8)
        return cls(coeff, tuple(map(float, origin)), float(spacing), source_sha256)

    def require_full(self):
        """The example crop can only be used on the example mesh."""
        if self.source_sha256 not in CHECKPOINTS.values():
            raise ValueError("A matching PHerc0332 FR20 checkpoint digest is required.")
        if (
            self.coefficients.shape != (*SHAPE, 3)
            or tuple(self.origin) != ORIGIN
            or self.spacing != STEP
        ):
            raise ValueError("Use a full FR20 correction. A cropped field is for the demo only.")
        return self

    def apply(self, xyz, *, inverse=False):
        """Transform XYZ. Set inverse=True when correcting the original surface."""
        a = points3(xyz)
        p = np.require(a.reshape(-1, 3), dtype=np.float32, requirements=["C", "A"])
        return _flow.warp(p, self.coefficients, self.origin, self.spacing, inverse).reshape(
            a.shape
        )

    def save(self, path: str | Path) -> None:
        """Store numeric data and JSON metadata. No serialised Python objects."""
        meta = {
            "format": FORMAT,
            "origin_xyz": list(map(float, self.origin)),
            "spacing": float(self.spacing),
            "source_sha256": self.source_sha256,
            "units": "L2 voxels",
            "axis_order": "zyx, components xyz",
            "direction": "scan to base",
            "coefficient_scale": 1 / 16,
        }
        # Match the original Linux NPZ layout on Windows too. The default
        # creator-system byte otherwise changes two bytes of the directory.
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            for key, array in (
                ("metadata", np.asarray(json.dumps(meta, sort_keys=True))),
                ("coefficients", self.coefficients),
            ):
                entry = ZipInfo(key + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                entry.create_system = 3
                entry.compress_type = ZIP_DEFLATED
                entry.external_attr = 0o600 << 16
                with archive.open(entry, "w", force_zip64=True) as out:
                    np.lib.format.write_array(out, array, allow_pickle=False)

    @classmethod
    def load(cls, path: str | Path):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
            if (
                meta.get("format") != FORMAT
                or meta.get("coefficient_scale") != 1 / 16
                or meta.get("direction") != "scan to base"
                or meta.get("units") != "L2 voxels"
                or meta.get("axis_order") != "zyx, components xyz"
            ):
                raise ValueError("Unsupported displacement convention or file format.")
            return cls(
                archive["coefficients"],
                tuple(meta["origin_xyz"]),
                float(meta["spacing"]),
                meta["source_sha256"],
            )


class Refined:
    """Compose the same correction and reference map in both directions."""

    def __init__(self, base: FR20, correction: Correction):
        if correction.source_sha256 and base.sha256 != correction.source_sha256:
            raise ValueError("This correction was fitted to a different checkpoint.")
        if isinstance(base, FR20):
            correction.require_full()
        self.base = base
        self.correction = correction
        self.dr = base.dr
        self.seed = base.seed

    def to_spiral(self, xyz):
        """Map a measured scan location to the corrected spiral."""
        return self.base.to_spiral(self.correction.apply(xyz))

    def to_scan(self, spiral):
        """Sample the corrected surface at given spiral ZYX coordinates."""
        return self.correction.apply(self.base.to_scan(spiral), inverse=True)
