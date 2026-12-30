"""Verify the numeric identity of released PHerc0332 corrections.

Use separately from the file-level SHA-256 check required for downloads.
A locally rebuilt NPZ can wrap identical arrays in different ZIP metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spiral_refine.correction import Correction
from spiral_refine.fr20 import digest


def check(path, record, name):
    field = Correction.load(path).require_full()
    if field.source_sha256 != record["checkpoint"]:
        raise ValueError("Mismatched source checkpoint")
    arr = field.coefficients
    if arr.dtype != np.int8:
        raise ValueError("Expected signed byte coefficients")
    numeric = hashlib.sha256(memoryview(np.ascontiguousarray(arr)).cast("B")).hexdigest()
    if numeric != record[name]["int8_c_sha256"]:
        raise ValueError("Coefficients differ from the archived numerical field")
    return digest(path) == record[name]["archive_sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(1, 2), required=True)
    parser.add_argument("--full", type=Path, required=True, help="Downloaded full-strength field")
    parser.add_argument("--half", type=Path, help="Locally derived half-strength field")
    args = parser.parse_args()
    records = json.loads((ROOT / "results/strength/fields.json").read_bytes())
    expected = records[str(args.seed)]
    if not check(args.full, expected, "seed"):
        raise ValueError("Downloaded full file differs from the published archive")
    print("Full field verified, including archive SHA-256.")
    if args.half:
        exact = check(args.half, expected, "half")
        detail = "archive also identical" if exact else "different archive bytes"
        print(f"Half field verified numerically ({detail}).")
