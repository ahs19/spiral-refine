"""SciPy implementation of the mesh correction for machines without a C++ build."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import map_coordinates


def warp(points, coefficients, origin, spacing, inverse):
    """Same midpoint rule and zero-extended cubic knots as native/warp.h.

    This implementation is intentionally small. Time and temporary memory
    scale with the number of query points, not the full grid volume. The
    stored array already contains B-spline coefficients, so prefilter=False
    is essential. 'constant' would handle the edges differently.
    """
    if not np.all(np.isfinite(points)):
        raise ValueError("invalid input coordinate")
    out = np.empty_like(points, dtype=np.float32)
    steps = max(1, math.ceil(48.0 / spacing))
    scale = (-1.0 if inverse else 1.0) / (32.0 * steps)
    for start in range(0, len(out), 65536):
        target = out[start : start + 65536]
        xyz = points[start : start + len(target)].astype(np.float64)
        for _ in range(steps):
            half = np.zeros_like(xyz)
            active = np.arange(len(half))
            for _ in range(32):
                loc = (xyz[active] - origin + half[active]) / spacing
                coords = loc[:, ::-1].T
                nxt = (
                    np.stack(
                        [
                            map_coordinates(
                                coefficients[..., k],
                                coords,
                                order=3,
                                output=np.float64,
                                mode="grid-constant",
                                cval=0,
                                prefilter=False,
                            )
                            for k in range(3)
                        ],
                        axis=-1,
                    )
                    * scale
                )
                diff = np.abs(nxt - half[active]).max(axis=1)
                half[active] = nxt
                active = active[diff >= 1.0e-7]
                if not len(active):
                    break
            xyz += 2 * half
        target[:] = xyz
    return out
