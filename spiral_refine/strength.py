"""Fixed sensitivity check. Halve every velocity coefficient, rounding to even.

This needs neither the scan nor a model. Only apply to an original
full-strength correction. The resulting motion is nonlinear in velocity.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .correction import Correction


def half_strength(c: Correction):
    """Scale by half before integration. A lookup table avoids a 3D float copy."""
    signed = np.arange(-128, 128, dtype=np.int16)
    values = np.rint(signed * 0.5).astype(np.int8)
    # Negative indices address the negative half of the table.
    lookup = np.roll(values, 128)
    reduced = lookup[c.coefficients]
    return Correction(reduced, c.origin, c.spacing, c.source_sha256)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError("Choose an unused destination")
    half_strength(Correction.load(args.source)).save(args.out)


if __name__ == "__main__":
    main()
