"""PHerc0332 geometric tests, independent of any fitting code.

Adapted from the Vesuvius Challenge frozen scoring scripts and Villa
0bddf2757 (see LICENSE-VILLA). All coordinates sent to a model are L2 XYZ.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass

import numpy as np
import tifffile
from scipy.ndimage import binary_erosion

from .data import Dataset
from .fr20 import TWO_PI, Z_BEGIN, Z_END

DEVELOPMENT_Z = (2900, 3540)


def _phase(spiral):
    angle = np.arctan2(spiral[:, 1], spiral[:, 2]) % TWO_PI
    return angle, np.linalg.norm(spiral[:, 1:], axis=1)


def load_lines(data: Dataset):
    """Use every eighth point of the 51 published traces."""
    lines = []
    for path in sorted(data.group("lines")):
        points = json.loads(path.read_text(encoding="utf-8"))["line_points"][::8]
        xyz = np.array([p["position"] if isinstance(p, dict) else p for p in points]) / 4.0
        seq = path.stem.split("_")[-1]
        lines.append((seq, xyz))
    return lines


def line_counts(model, xyz):
    """Centre one continuous line once. Count off-model points as misses."""
    within = (xyz[:, 2] >= Z_BEGIN + 2) & (xyz[:, 2] < Z_END - 2)
    w = np.full(len(xyz), np.nan)
    if within.sum() >= 2:
        angle, r = _phase(model.to_spiral(xyz[within]))
        lifted = (r - np.unwrap(angle) / TWO_PI * model.dr) / model.dr
        w[within] = lifted - np.median(lifted)
    a = np.abs(w)
    ok = a <= 3.0
    jumps = (np.abs(np.diff(w)) > 0.5) & ok[:-1] & ok[1:]
    return {
        "points": len(xyz),
        "scored": int(ok.sum()),
        "n025": int((a < 0.25).sum()),
        "n05": int((a < 0.5).sum()),
        "jumps": int(jumps.sum()),
    }


def aggregate_lines(rows):
    n = sum(r["points"] for r in rows)
    scored = sum(r["scored"] for r in rows)
    if n == 0 or scored == 0:
        raise ValueError("No scored trace points")
    jumps = sum(r["jumps"] for r in rows)
    q = sum(r["n025"] for r in rows)
    h = sum(r["n05"] for r in rows)
    return {
        "lines": len(rows),
        "points": n,
        "scored": scored,
        "off_model": n - scored,
        # scores_trim defines f025/f05 on scored points. Include the frozen
        # unconditional scores too, to prevent gains from dropping a point.
        "f025": q / scored,
        "f05": h / scored,
        "f025_cens": q / n,
        "f05_cens": h / n,
        "jumps": jumps,
        "jumps_per_1k": 1000 * jumps / scored,
    }


def score_lines(model, lines):
    rows = []
    for seq, xyz in lines:
        z = float(np.mean(xyz[:, 2]))
        dev = DEVELOPMENT_Z[0] <= z <= DEVELOPMENT_Z[1]
        row = {"seq": seq, "mean_z": z, "subset": "development" if dev else "held"}
        rows.append({**row, **line_counts(model, xyz)})
    out = {"all": aggregate_lines(rows)}
    for name in ("development", "held"):
        sub = [r for r in rows if r["subset"] == name]
        if sub:
            out[name] = aggregate_lines(sub)
    out["per_line"] = rows
    return out


def score_fibres(model, records):
    """Score absolute winding, with an independent decision for every point.

    A phase disagreement over .4 is a reject. Rejects are incorrect. Unlike
    the slice-line test there is no fitted per-fibre offset.
    """
    xyz = np.array([r["p"] for r in records], dtype=np.float32)
    w = np.array([r["w_cont"] for r in records], dtype=float)
    names = np.array([r["source_fiber"] for r in records])
    if np.any((xyz[:, 2] < Z_BEGIN) | (xyz[:, 2] >= Z_END)):
        raise ValueError("Unexpected out-of-range fibre for the frozen benchmark")
    angle, r = _phase(model.to_spiral(xyz))
    q = np.maximum(0, r - angle / TWO_PI * model.dr) / model.dr
    raw = w - angle.astype(np.float64) / TWO_PI
    target = np.rint(raw)
    reject = (~np.isfinite(raw)) | (~np.isfinite(q)) | (np.abs(raw - target) > 0.4)
    bad = reject | (np.abs(q - target) >= 0.5)
    rows = []
    for name in np.unique(names):
        m = names == name
        rows.append(
            {
                "fibre": str(name),
                "n": int(m.sum()),
                "off": int(bad[m].sum()),
                "off_rate": float(bad[m].mean()),
            }
        )
    return {
        "fibres": len(rows),
        "points": len(bad),
        "off": int(bad.sum()),
        "rejected": int(reject.sum()),
        "equal_fibre_off": float(np.mean([r["off_rate"] for r in rows])),
        "pooled_off": float(bad.mean()),
        "per_fibre": rows,
    }


def quad_centres(xyz):
    """Erode the valid vertex mask by one 4-connected cell and average corners."""
    mask = binary_erosion(np.any(xyz != -1.0, axis=-1), border_value=0)
    a, b, c, d = xyz[:-1, :-1], xyz[:-1, 1:], xyz[1:, :-1], xyz[1:, 1:]
    ok = mask[:-1, :-1] & mask[:-1, 1:] & mask[1:, :-1] & mask[1:, 1:]
    corners = np.stack([a[ok], b[ok], c[ok], d[ok]], axis=1)
    z = corners[..., 2]
    inside = (z.max(axis=1) >= Z_BEGIN) & (z.min(axis=1) < Z_END)
    selected = ok.copy()
    selected[ok] = inside
    return selected, corners[inside].mean(axis=1)


def patch_targets(mask, theta, shifted, dr):
    """Propagate winding offsets to row runs connected to the central run.

    This is the packed Villa patch test. Unwrap within each row at the angle
    seam, connect adjacent rows through the middle of each overlap and choose
    a single integer from the lower median of the central-column values.
    Disconnected components are unscored and count against the denominator.
    """
    if mask.sum() != len(theta) or len(theta) != len(shifted):
        raise ValueError("A phase value is required for every valid quad")
    out = np.full(len(theta), np.nan, dtype=np.float32)
    if not len(theta):
        return out
    cols = np.flatnonzero(mask.any(axis=0))
    mid = cols[len(cols) // 2]
    centre_rows = np.flatnonzero(mask[:, mid])
    centre = centre_rows[len(centre_rows) // 2]
    # Represent a run by (first column, exclusive end, storage index).
    runs = []
    neighbors = []
    previous = []
    centre_indices = {}
    seed = None
    pos = 0
    for i, row in enumerate(mask):
        current = []
        ends = np.flatnonzero(np.diff(row.astype(np.int8), prepend=0, append=0))
        for left, right in ends.reshape(-1, 2):
            run = len(runs)
            runs.append((left, right, pos))
            neighbors.append([])
            if left <= mid < right:
                centre_indices[run] = pos + mid - left
                if i == centre:
                    seed = run
            for prev in previous:
                l, r, top = runs[prev]
                low = max(l, left)
                high = min(r, right)
                if high <= low:
                    continue
                anchor = (low + high - 1) // 2
                t = top + anchor - l
                b = pos + anchor - left
                neighbors[prev].append((run, t, b))
                neighbors[run].append((prev, b, t))
            current.append(run)
            pos += right - left
        previous = current
    if seed is None:
        return out
    # Reset the cumulative winding at the start of every contiguous run.
    delta = np.diff(theta, prepend=np.float32(0))
    jumps = (delta > np.pi).astype(np.int32) - (delta < -np.pi).astype(np.int32)
    starts = np.array([r[2] for r in runs])
    jumps[starts] = 0
    carry = np.cumsum(jumps)
    lengths = np.diff(np.r_[starts, len(theta)])
    local = (carry - np.repeat(carry[starts], lengths)).astype(np.float32) * dr
    unwrapped = shifted + local
    offsets = np.full(len(runs), np.nan, dtype=np.float32)
    offsets[seed] = local[centre_indices[seed]]
    queue = deque([seed])
    while queue:
        src = queue.popleft()
        for dst, i, j in neighbors[src]:
            if np.isfinite(offsets[dst]):
                continue
            offsets[dst] = offsets[src] + np.rint((unwrapped[j] - unwrapped[i]) / dr) * dr
            queue.append(dst)
    central = sorted(
        unwrapped[i] - offsets[j] for j, i in centre_indices.items() if np.isfinite(offsets[j])
    )
    median = central[(len(central) - 1) // 2]
    target = np.floor(median / dr + 0.5) * dr
    out[:] = target - local + np.repeat(offsets, lengths)
    return out


@dataclass
class Patches:
    names: list[str]
    masks: list[np.ndarray]
    xyz: np.ndarray
    boundaries: np.ndarray

    @classmethod
    def read(cls, data: Dataset):
        """Load just the frozen 597-patch test set, verifying its area exactly."""
        (manifest,) = [p for p in data.group("patches") if p.suffix == ".json"]
        areas = json.loads(manifest.read_text())["patches"]
        masks = []
        points = []
        for key in sorted(areas):
            if "/" in key or "\\" in key or not key.endswith(".tifxyz"):
                raise ValueError("Invalid patch name")
            folder = data.patch_dir(key)
            xyz = np.stack([tifffile.imread(folder / f"{k}.tif") for k in "xyz"], axis=-1)
            mask, p = quad_centres(xyz)
            if len(p) * 400 != areas[key]:
                raise ValueError(f"Unexpected frozen area for {key}")
            points.append(p)
            masks.append(mask)
        ends = np.cumsum([0] + list(map(len, points)))
        return cls(sorted(areas), masks, np.concatenate(points), ends)

    def score(self, model):
        """Require both the spiral residual and the inverse physical residual."""
        dr = np.float32(model.dr)
        sp = model.to_spiral(self.xyz)
        t, r = _phase(sp)
        shifted = np.maximum(0, r - t / TWO_PI * dr)
        tr = np.full_like(r, np.nan)
        for m, i, j in zip(self.masks, self.boundaries[:-1], self.boundaries[1:], strict=True):
            tr[i:j] = patch_targets(m, t[i:j], shifted[i:j], dr)
        ok = np.isfinite(tr) & (np.rint(tr / dr) >= 0)
        ideal = sp.copy()
        target_r = tr + t / TWO_PI * dr
        ideal[ok, 1] = target_r[ok] * np.sin(t[ok])
        ideal[ok, 2] = target_r[ok] * np.cos(t[ok])
        distance = np.linalg.norm(model.to_scan(ideal) - self.xyz, axis=1)
        satisfied = ok & (np.abs(shifted - tr) <= 0.45 * dr) & (distance <= 6.0)
        rows = []
        for key, i, j in zip(self.names, self.boundaries[:-1], self.boundaries[1:], strict=True):
            rows.append({"name": key, "quads": int(j - i), "satisfied": int(satisfied[i:j].sum())})
        return {
            "patches": len(rows),
            "quads": len(ok),
            "satisfied": int(satisfied.sum()),
            "fraction": float(satisfied.mean()),
            "area_weighted_voxels": int(satisfied.sum() * 400),
            "median_distance_valid": float(np.median(distance[ok])),
            "per_patch": rows,
        }
