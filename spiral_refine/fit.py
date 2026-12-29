"""Refine a fixed PHerc0332 FR20 fit without changing its weights.

Only the original checkpoint, axis, M7 skeletons, Lasagna sidecars and
training anchors enter the fit. The benchmark code is a separate module.
All dimensions here are L2. A full-resolution correction is applied to L0
meshes by scaling coordinates by 1/4, evaluating the inverse and scaling back.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from . import _native, tracks
from .correction import ORIGIN, SHAPE, STEP, Correction
from .data import FIT, Dataset
from .fr20 import FR20, winding

# Centre 2x2x2 quadrature at multiples of four. A slab boundary shared
# between solves has identical coordinates, reference height, and stencils.
# The frozen lattice dimensions are shared with the correction reader.


@dataclass(frozen=True)
class Settings:
    offset: float = -0.04
    fidelity_width: float = 0.33
    observation_weight: float = 2.0
    density_power: float = 0.7
    interpolation_compensation: float = 0.15
    anchor_weight: float = 25.0
    tangential: float = 0.38
    normal: float = 0.15
    magnitude_scale: float = 0.82
    membrane: float = 0.09
    ridge: float = 0.06
    iterations: int = 18
    tolerance: float = 0.00018
    gradient_mix: float = 0.6
    gradient_floor: float = 0.015
    clip: float = 4.8
    gain: float = 0.83


def reference_grid(model: FR20, path: Path, progress=print):
    """Generate the 148M reference heights in batches. Resume at a flushed boundary."""
    pos = path.with_suffix(".count")
    j = int(pos.read_text()) if pos.exists() else 0
    if j:
        grid = np.load(path, mmap_mode="r+")
        if grid.shape != SHAPE or grid.dtype != np.float32 or not 0 <= j <= len(grid):
            raise ValueError("Unexpected partial grid. Use a new work directory.")
    else:
        grid = np.lib.format.open_memmap(path, mode="w+", dtype="f4", shape=SHAPE)
    for i in range(j, len(grid), 4):
        slab = grid[i : i + 4]
        xyz = np.indices(slab.shape, dtype="f4").reshape(3, -1)[::-1].T.copy()
        xyz[:, 2] += i
        xyz *= STEP
        xyz += ORIGIN
        slab[:] = model.height(xyz).reshape(slab.shape)
        if i % 40 == 0 or i + len(slab) == len(grid):
            grid.flush()
            tmp = pos.with_suffix(".new")
            tmp.write_text(str(i + len(slab)))
            tmp.replace(pos)
            progress(f"Reference grid {i + len(slab)}/{len(grid)}")
    return grid


def graph_evidence(model, data, cache, progress):
    paths = [cache / f"{key}.npy" for key in ("nodes", "edges", "weights", "marks")]
    if not all(p.exists() for p in paths):
        progress("Building signed links between track sections.")
        arrays = tracks.build_graph(data, model)
        for p, a in zip(paths, arrays):
            store_array(p, a)
        del arrays, a
    graph = [np.load(p, mmap_mode="r") for p in paths]
    marks = graph[-1]
    progress(f"{len(graph[0]):,} nodes, {len(graph[1]):,} links, {len(marks):,} marks.")
    qpath = cache / f"intercepts_{model.seed}.npy"
    if not qpath.exists():
        progress("Mapping the track samples to FR20.")
        store_array(qpath, tracks.intercepts(model, marks))
    intercept = np.load(qpath, mmap_mode="r")
    mpath = cache / f"turns_{model.seed}.npy"
    if not mpath.exists():
        store_array(mpath, tracks.lift(*graph, intercept, progress))
    return marks, intercept, np.load(mpath, mmap_mode="r")


def store_array(path, array):
    temp = path.with_suffix(".new.npy")
    np.save(temp, array, allow_pickle=False)
    temp.replace(path)


def read_anchors(model, data):
    anchors = json.loads(data.file("anchors").read_text())
    p = np.asarray([r["p"] for r in anchors], np.float32)
    w = np.asarray([r["w_cont"] for r in anchors], np.float64)
    q, t = winding(model.to_spiral(p), model.dr)
    count = np.rint(w - t)
    valid = np.abs(w - t - count) <= 0.4
    return p[valid], (count - q)[valid].astype(np.float32)


def interpolate(base, origin, xyz):
    return map_coordinates(
        base, ((xyz - np.asarray(origin)) / STEP).T[::-1], order=1, mode="nearest"
    )


def observations(base, origin, marks, intercept, mu, anchors, cfg: Settings):
    """Local point targets. Compensate for the interpolation error of the base.

    At a mark the desired lifted height is round(mu-offset)+offset+azimuth.
    Preserve a fraction of (trilinear height - exact height), since the final
    deformation is applied to FR20 itself. Clip influence, not the integer
    count. No local sorting or matching to a scored trace takes place here.
    """
    z0 = origin[2]
    z1 = z0 + (len(base) - 1) * STEP
    i, j = np.searchsorted(marks[:, 2], [z0, z1])
    m = marks[i:j]
    p = m[:, :3]
    q = intercept[i:j]
    local = mu[m[:, 8].astype(np.int32)]
    delta = np.rint(local - cfg.offset) + cfg.offset - q
    w = np.exp(-0.5 * (delta / cfg.fidelity_width) ** 2)
    w *= np.clip(0.082 / np.maximum(0.02, m[:, 6]), 0.4, 1.45) ** cfg.density_power
    linear = interpolate(base, origin, p)
    exact = q + m[:, 7] + 0.5
    goal = linear + delta + (exact - linear) * (1 - cfg.interpolation_compensation)
    pos, d = anchors
    select = (pos[:, 2] >= z0) & (pos[:, 2] < z1)
    pos = pos[select]
    d = d[select]
    obs = np.empty((len(p) + len(pos), 5), np.float32)
    obs[: len(p), :3] = p
    obs[: len(p), 3] = goal
    obs[: len(p), 4] = w * cfg.observation_weight
    obs[len(p) :, :3] = pos
    obs[len(p) :, 3] = interpolate(base, origin, pos) + d
    obs[len(p) :, 4] = cfg.anchor_weight * np.exp(-0.5 * (d / 0.36) ** 2)
    return obs


def solve_slab(base, origin, axis, sparse, obs, cfg):
    # Shift the coordinate frame by 2 so addresses of the first density tap
    # in each cell are integral multiples of four. Shift the axis as well.
    aligned = np.asarray(origin) + 2
    xyz = obs.copy()
    xyz[:, :3] += 2
    top = aligned[2] + (len(base) - 1) * STEP
    centre = (axis(np.arange(top + 1) - 2) + 2).astype(np.float32)
    return _native.fit_slab(
        base,
        aligned.tolist(),
        STEP,
        centre,
        *sparse,
        xyz,
        cfg.tangential,
        cfg.magnitude_scale,
        cfg.membrane,
        cfg.normal,
        cfg.ridge,
        cfg.iterations,
        cfg.tolerance,
    )


def windows(depth, length=128, overlap=24):
    """Half-cosine overlap, including both end nodes."""
    if depth < 3 or length <= 2 * overlap or overlap < 2:
        raise ValueError("Invalid slab layout.")
    i = 0
    while True:
        j = min(i + length + 1, depth)
        if j >= depth - overlap:
            j = depth
        weights = np.ones(j - i, np.float32)
        lead = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, overlap + 1))).astype(np.float32)
        if i:
            weights[: len(lead)] = lead
        if j < depth:
            weights[-len(lead) :] = lead[::-1]
        yield i, j, weights
        if j == depth:
            break
        i = j - 1 - overlap


def fit_field(model, data, grid, evidence, cfg, progress):
    marks, intercept, mu = evidence
    anchors = read_anchors(model, data)
    sparse = tracks.fields(data)
    field = np.zeros_like(grid, subok=False)
    info = []
    for i, j, blend in windows(len(grid)):
        time0 = time.monotonic()
        origin = (*ORIGIN[:2], ORIGIN[2] + i * STEP)
        base = grid[i:j]
        obs = observations(base, origin, marks, intercept, mu, anchors, cfg)
        solved, its, rel = solve_slab(base, origin, model.centre, sparse, obs, cfg)
        if not np.all(np.isfinite(solved)) or rel > 0.01:
            raise ArithmeticError(f"Check ill-conditioned slab {i}:{j}, relative residual {rel}")
        field[i:j] += solved * blend[:, None, None]
        info.append(
            {
                "start": i,
                "stop": j,
                "iterations": its,
                "relative_residual": rel,
                "records": len(obs),
                "seconds": round(time.monotonic() - time0, 2),
            }
        )
        progress(f"Height slab {i}:{j} in {info[-1]['seconds']}s, relative residual {rel:.3g}.")
        del obs, solved
    return field, info


def velocity(base, solved, cfg, batch=24):
    """First-order normal displacement with a floor in low-slope areas."""
    if solved.shape != base.shape or min(base.shape) < 3:
        raise ValueError("Need matching 3D fields with at least 3 nodes per axis.")
    result = np.empty((*base.shape, 3), np.float32)
    for i in range(0, len(base), batch):
        j = min(i + batch, len(base))
        a = max(0, i - 2)
        b = min(j + 2, len(base))
        grad = np.stack(np.gradient(base[a:b], STEP, edge_order=2)[::-1], axis=-1)
        grad *= 1 - cfg.gradient_mix
        for d, g in enumerate(np.gradient(solved[a:b], STEP, edge_order=2)[::-1]):
            grad[..., d] += cfg.gradient_mix * g
        grad = grad[i - a : j - a]
        norm = np.sqrt(np.sum(grad**2, axis=-1)) + 1.0e-7
        amount = (solved[i:j] - base[i:j]) * norm / (norm**2 + cfg.gradient_floor**2)
        amount = np.clip(amount, -cfg.clip, cfg.clip) * cfg.gain
        result[i:j] = grad * (amount / norm)[..., None]
    for ax in range(3):
        v = np.swapaxes(result, 0, ax)
        distance = np.minimum(np.arange(len(v)), np.arange(len(v))[::-1])
        fade = 0.5 - 0.5 * np.cos(np.pi * np.clip((distance - 1) / 6.0, 0, 1))
        v *= fade[:, None, None, None].astype(np.float32)
    return result


def fit(data: Dataset, seed: int, work: Path, out: Path, progress=print):
    """Reconstruct from digest-checked originals. Use a private work directory."""
    start = time.monotonic()
    cfg = Settings()
    cache = Path(work) / "tracks_180x4_v1"
    cache.mkdir(exist_ok=True, parents=True)
    data.verify(FIT)
    model = FR20(data.checkpoint(seed), data.file("axis"))
    evidence = graph_evidence(model, data, cache, progress)
    grid = reference_grid(model, cache / f"grid_{seed}.npy", progress)
    solved, report = fit_field(model, data, grid, evidence, cfg, progress)
    del evidence
    v = velocity(grid, solved, cfg)
    del grid, solved
    correction = Correction.from_velocity(v, ORIGIN, STEP, model.sha256)
    del v
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    correction.save(out)
    info = {
        "seed": seed,
        "checkpoint_sha256": model.sha256,
        "settings": asdict(cfg),
        "slabs": report,
        "total_seconds": round(time.monotonic() - start, 2),
    }
    out.with_suffix(".fit.json").write_text(json.dumps(info, indent=2) + "\n")
    progress(f"Wrote {out} in {info['total_seconds']}s.")
    return correction
