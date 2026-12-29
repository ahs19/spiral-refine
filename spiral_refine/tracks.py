"""Skeleton geometry and robust, lifted winding estimates.

Only the *horizontal* subset of the published TTA database is read. The
columns of a mark are x,y,z, the signed unit normal, pitch density, local
scan azimuth (turns, with a minus sign), and graph node number. Each node
covers at most 180 skeleton vertices. Edges carry an integer turn increment.
"""

from __future__ import annotations

import pickletools
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags

from . import _native
from .data import Dataset
from .fr20 import FR20, winding


def read_skeletons(path: Path):
    """Read known little-endian int32 traces without executing pickles."""
    chunks, lengths = [], []
    uri = path.resolve().as_uri() + "?immutable=1&mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        keys = [k for (k,) in db.execute("SELECT key FROM Dict") if k.startswith(b"h:")]
        for key in sorted(keys, key=lambda s: int(s[2:])):
            blob = db.execute("SELECT value FROM Dict WHERE key=?", (key,)).fetchone()[0]
            if len(blob) <= 5:
                continue
            parts = [
                np.frombuffer(b, dtype="<i4").reshape(-1, 3)
                for opcode, b, _ in pickletools.genops(blob)
                if opcode.name == "BYTEARRAY8"
            ]
            if not parts or b"i4" not in blob or b"numpy" not in blob:
                raise ValueError(f"Unrecognised database record {key!r}")
            chunks.append(np.concatenate(parts))
            lengths.extend(map(len, parts))
    offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    if len(lengths) != 253_150 or offsets[-1] != 65_326_165:
        raise ValueError("Unexpected horizontal skeleton count or geometry.")
    return np.concatenate(chunks), offsets


def fields(data: Dataset):
    """Read sparse 32³ bricks sharing a lookup table, on the four-voxel grid."""
    mag, table0, nx, ny, table1 = sorted(data.group("fields"))
    table = np.load(table0, allow_pickle=False)
    if not np.array_equal(table, np.load(table1, allow_pickle=False)):
        raise ValueError("Mismatched normal and magnitude grids.")
    return (
        *[np.memmap(p, mode="r", dtype=np.uint8).reshape((-1, 32, 32, 32)) for p in (nx, ny, mag)],
        table,
    )


def build_graph(data: Dataset, model: FR20, section=None):
    """Assemble the constraint graph without any validation records."""
    pts, idx = read_skeletons(data.file("tracks"))
    ids = np.arange(len(idx) - 1, dtype=np.int32)
    z = pts[idx[:-1], 0]
    if section is not None:
        lo, hi = section
        ids = ids[(z >= lo) & (z < hi)]
    axis = model.centre(np.arange(int(z.max()) + 1)).astype("f4")
    return _native.links(pts, idx, ids, axis, *fields(data), 4, 180)


def intercepts(model: FR20, marks):
    """Lift the intercept onto the continuous branch of its skeleton node."""
    values = np.empty(len(marks), np.float32)
    for j in range(0, len(marks), 400_000):
        s = slice(j, j + 400_000)
        q, t = winding(model.to_spiral(marks[s, :3]), model.dr)
        values[s] = q + np.rint(t - (marks[s, 7] + 0.5))
    return values


def lift(nodes, edges, weights, marks, intercept, progress=None):
    """Iteratively reweighted least squares for local turn labels.

    Solve a weighted Laplacian system for real labels at every iteration.
    Tighten the edge loss and introduce soft attraction to integer windings
    after the first solve. A small positive fidelity term pins components.
    The model and graph are both fallible, especially around crushed sheets.
    """
    import pyamg

    n = len(nodes)
    if not n or len(intercept) != len(marks):
        raise ValueError("Missing nodes or unmatched marks")
    i = marks[:, 8].astype(np.int32)
    a, b, d, kind = edges.T
    scale = weights * np.array([40.0, 6.0, 2.0, 0.33, 0.03])[kind]
    y = intercept + 0.06
    mu = np.bincount(i, y, minlength=n) / np.maximum(np.bincount(i, minlength=n), 1)
    for it, eps in enumerate((0.7, 0.37, 0.21, 0.155, 0.115)):
        error = mu[b] - mu[a] - d
        z = scale * (eps**2 / (eps**2 + error**2))
        mass = 0.01 / (1 + ((y - mu[i]) / (0.25 + eps * 0.6)) ** 2) ** 0.65
        diag = np.bincount(i, mass, minlength=n)
        rhs = np.bincount(i, y * mass, minlength=n)
        del mass
        if it:
            t = min(1, it / 3) * diag
            diag += t
            rhs += t * np.rint(mu)
        off = csr_matrix((-z, (a, b)), shape=(n, n))
        off = off + off.T
        matrix = (off + diags(diag - np.asarray(off.sum(axis=1)).ravel() + 1.0e-8)).tocsr()
        rhs += np.bincount(b, z * d, minlength=n) - np.bincount(a, z * d, minlength=n)
        del off
        mg = pyamg.ruge_stuben_solver(matrix, max_levels=8, max_coarse=30)
        residuals = []
        mu = mg.solve(rhs, x0=mu, tol=1.0e-7, maxiter=35, accel="cg", residuals=residuals)
        if progress:
            progress(
                f"Graph pass {it + 1}/5, residual {residuals[-1] / max(np.linalg.norm(rhs), 1.0e-12):.3g}."
            )
        del mg, matrix
    if not np.all(np.isfinite(mu)):
        raise ArithmeticError("Graph solve failed.")
    return mu - 0.06
