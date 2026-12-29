"""Numerical and failure-mode checks on a fixed correction, never used to fit it."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .benchmark import dump
from .correction import Correction, Refined
from .data import Dataset
from .fr20 import FR20, TWO_PI
from .metrics import Patches, load_lines

CUTS = (0.30, 0.40, 0.50, 0.60, 0.75, 1.0)
PROBS = (0.0, 0.005, 0.05, 0.50, 0.95, 0.995, 1.0)


def stats(v):
    return {f"{x:g}": float(q) for x, q in zip(PROBS, np.quantile(v, PROBS), strict=True)}


def correction_checks(c: Correction, p, epsilon=0.5):
    """Use centred differences in scan coordinates, retaining XYZ order."""
    p = np.asarray(p, np.float32)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or epsilon <= 0:
        raise ValueError("Need a nonempty list of XYZ points and a positive interval.")
    f = c.apply(p)
    b = c.apply(f, inverse=True)
    delta = np.abs(b - p)
    v = np.linalg.norm(f - p, axis=-1)
    direction = np.eye(3, dtype=np.float32) * epsilon
    jac = np.stack([(c.apply(p + e) - c.apply(p - e)) / (2 * epsilon) for e in direction], axis=-1)
    det = np.linalg.det(jac)
    return {
        "samples": len(p),
        "finite_difference_half_step": epsilon,
        "displacement": stats(v),
        "roundtrip_max_xyz": delta.max(axis=0).tolist(),
        "roundtrip_max_abs": float(delta.max()),
        "determinant": stats(det),
        "nonpositive_determinants": int((det <= 0).sum()),
    }


def trace_profile(model, xyz):
    """Match the frozen line convention. For this scan all 51 lines lie inside the fit."""
    s = model.to_spiral(xyz)
    angle = np.arctan2(s[:, 1], s[:, 2]) % TWO_PI
    r = np.linalg.norm(s[:, 1:], axis=1)
    w = (r - np.unwrap(angle) / TWO_PI * model.dr) / model.dr
    w = w - np.median(w)
    valid = np.abs(w) <= 3.0
    return np.abs(np.diff(w)), valid[1:] & valid[:-1], np.abs(w)


def changes(old, new):
    return {
        "both": int((new & old).sum()),
        "reference_only": int((old & ~new).sum()),
        "refined_only": int((new & ~old).sum()),
        "neither": int((~new & ~old).sum()),
    }


def sensitivity(base, model, lines):
    by_model = []
    for arm in (base, model):
        values = [trace_profile(arm, xyz) for _, xyz in lines]
        by_model.append([np.concatenate(c) for c in zip(*values, strict=True)])
    (d, v, a), (e, u, b) = by_model
    common = v & u
    report = {
        "common_edges": int(common.sum()),
        "union_edges": int((u | v).sum()),
        "unconditional_quarter_turn": changes(a < 0.25, b < 0.25),
        "unconditional_half_turn": changes(a < 0.5, b < 0.5),
        "median_absolute_error": [float(np.median(a)), float(np.median(b))],
        "jumps_on_common_edges": {f"{c:.2f}": changes(d[common] > c, e[common] > c) for c in CUTS},
        "jumps_all_eligible_edges": [int(((d > 0.5) & v).sum()), int(((e > 0.5) & u).sum())],
    }
    # Keep the best-remedied and worst-introduced jump examples together.
    active = common & ((d > 0.5) | (e > 0.5))
    if active.any():
        lengths = [len(p) - 1 for _, p in lines]
        starts = np.cumsum([0] + lengths)

        def example(ix):
            row = int(np.searchsorted(starts, ix, side="right") - 1)
            seg = int(ix - starts[row])
            seq, xyz = lines[row]
            return {
                "seq": seq,
                "edge": seg,
                "xyz0": xyz[seg].tolist(),
                "xyz1": xyz[seg + 1].tolist(),
                "reference": float(d[ix]),
                "refined": float(e[ix]),
            }

        ix = np.flatnonzero(active)
        shifts = e[ix] - d[ix]
        report["largest_decrease"] = example(ix[np.argmin(shifts)])
        report["largest_increase"] = example(ix[np.argmax(shifts)])
    return report


def audit(data, seed, correction_path):
    data.verify(["lines", "patches"])
    base = FR20(data.checkpoint(seed), data.file("axis"))
    c = Correction.load(correction_path)
    model = Refined(base, c)
    lines = load_lines(data)
    p = np.concatenate([v for _, v in lines])[::7]
    q = Patches.read(data).xyz[::17]
    probes = np.concatenate([p, q])
    return {
        "seed": seed,
        "every_seventh_line_point": len(p),
        "every_seventeenth_patch_point": len(q),
        "warp": correction_checks(c, probes),
        "trace": sensitivity(base, model, lines),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--seed", type=int, choices=[1, 2], required=True)
    p.add_argument("--correction", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    dump(args.out, audit(Dataset(args.data), args.seed, args.correction))


if __name__ == "__main__":
    main()
