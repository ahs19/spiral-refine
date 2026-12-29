"""CPU evaluation of the two published FR20 checkpoints.

FR20-specific geometry comes from the public run at Villa revision
0bddf2757. Read only the ten raw tensor members of a known checkpoint.
In particular, the training-state pickle is never deserialised.
"""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

CHECKPOINTS = {
    1: "4592ac0c0066e6c2b422e186d8236f28993aa46932f53c860936e5e316e9a5c8",
    2: "64e43ad050ba0a38b45be24ea6dbc350c8eb705de65a71576b11a153c5315fa3",
}
AXIS_SHA256 = "c00ac929eb4760834412b76e41b121fcc58e509953aa17eb2acb0be3104f8978"
Z_BEGIN, Z_END = 690, 8395
Z_MARGIN = 160
RADIUS = 2000
TWO_PI = 2 * np.pi
# Stored order, not feature layout. The two velocity lattices have ragged rings.
_SHAPES = (
    (),
    (167, 2, 2),
    (16,),
    (100,),
    (17,),
    (101,),
    (2, 3, 66, 755),
    (2, 3, 401, 31103),
    (334, 12826),
    (70,),
)


def digest(path: Path) -> str:
    """Stream even multi-gigabyte files without bringing them into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as src:
        for chunk in iter(lambda: src.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_axis(path: Path):
    """Return raw L2 (x,y) centreline interpolation indexed by z."""
    if digest(path) != AXIS_SHA256:
        raise ValueError("Unexpected PHerc0332 centreline. Check the input version.")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    points = sorted((p["z"], p["x"], p["y"]) for p in data["control_points"])
    c = np.array(points, np.float32)
    return interp1d(c[:, 0], c[:, 1:], axis=0, fill_value="extrapolate")


def _read_tensors(checkpoint: Path) -> list[np.ndarray]:
    # Called only after digest verification. Never call pickle.load or torch.load.
    arrays = []
    with zipfile.ZipFile(checkpoint) as z:
        root = "checkpoint_fitted.ckpt/"
        if z.read(root + "byteorder") != b"little":
            raise ValueError("Unsupported byte order")
        for number, shape in enumerate(_SHAPES):
            key = root + f"data/{number}"
            dtype = np.dtype("<i8" if 2 <= number <= 5 else "<f4")
            if z.getinfo(key).file_size != math.prod(shape) * dtype.itemsize:
                raise ValueError(f"Unexpected size for {key}")
            arrays.append(np.frombuffer(z.read(key), dtype).reshape(shape))
    return arrays


def _velocity(a: np.ndarray) -> np.ndarray:
    """Pack channels together so one cubic tap is a four-float load."""
    slab, _, z, phi = a.shape
    packed = np.empty((slab, z, phi, 4), np.float32)
    packed[..., :3] = np.moveaxis(a, 1, -1)
    packed[..., 3] = 0.0
    return packed


def _parameters(arrays: list[np.ndarray], centre):
    # The unshifted gap at zero latent is dr. The local log-gap slope is 200.
    logit, matrix, _, _, offsets_l, offsets_h, low, high, gap, knots = arrays
    dr = float(np.logaddexp(np.float32(0), logit * np.float32(12))) + 1.0
    softplus = math.log1p(math.exp(4.0))
    scale = 200.0 * 20.0 / 19.0 * softplus * (1.0 + math.exp(-4.0))
    gap = gap * np.float32(0.3)
    gap[:, 0] = 0.0
    gap *= np.float32(scale)
    gap += 4.0
    # PyTorch grid_sample with align_corners=True.
    knots = knots / knots[-1] * (gap.shape[1] - 1)
    axis = centre(np.arange(Z_BEGIN, Z_END))[:, ::-1].astype(np.float32)
    filtered = gaussian_filter1d(axis, 75.0, axis=0, mode="nearest")
    params = [
        Z_BEGIN - Z_MARGIN,
        Z_END - Z_BEGIN + 2 * Z_MARGIN,
        RADIUS,
        Z_BEGIN,
        dr,
        1.0,
        (dr - 1.0) / softplus,
        -1.0,
    ]
    return (
        np.array(params, np.float32),
        filtered,
        matrix * 40,
        gap,
        knots,
        _velocity(low),
        offsets_l.astype(np.int32),
        _velocity(high),
        offsets_h.astype(np.int32),
    )


def points3(x: np.ndarray) -> np.ndarray:
    """Check the point dimension before processing a grid or point list."""
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 0 or a.shape[-1] != 3:
        raise ValueError("Coordinates must have shape (..., 3).")
    return a


class FR20:
    """Reference spiral transform with no dependency on PyTorch or a GPU.

    Scan coordinates are L2 XYZ. Spiral coordinates are (z, y, x) with
    x=r cos(theta) and y=r sin(theta). Phase k=r/dr-theta/(2*pi) wraps
    by one at the angular seam. All grid shapes are preserved.
    """

    def __init__(self, checkpoint: str | Path, axis: str | Path):
        path = Path(checkpoint)
        sha = digest(path)
        self.seed = next((i for i, h in CHECKPOINTS.items() if h == sha), None)
        if self.seed is None:
            raise ValueError("Unknown checkpoint. This reader is restricted to PHerc0332 FR20.")
        self.sha256 = sha
        self.centre = read_axis(Path(axis))
        self._params = _parameters(_read_tensors(path), self.centre)
        self.dr = float(self._params[0][4])
        for a in self._params:
            a.setflags(write=False)

    def _map(self, x: np.ndarray, to_ideal: bool) -> np.ndarray:
        try:
            from . import _native
        except ImportError as e:
            raise RuntimeError(
                "Build the CPU extension to evaluate FR20. The offline mesh demo works without it."
            ) from e
        a = points3(x)
        flat = np.require(a.reshape(-1, 3), dtype=np.float32, requirements=["C", "A"])
        result = _native.fr20(flat, to_ideal, *self._params)
        return result.reshape(a.shape)

    def to_spiral(self, xyz: np.ndarray) -> np.ndarray:
        """Map L2 XYZ into ideal spiral ZYX."""
        return self._map(points3(xyz)[..., ::-1], True)

    def to_scan(self, spiral: np.ndarray) -> np.ndarray:
        """Map ideal spiral ZYX into L2 XYZ."""
        return self._map(spiral, False)[..., ::-1].copy()

    def height(self, xyz: np.ndarray) -> np.ndarray:
        """Seam-free radial height, using a local branch near the scan angle."""
        a = points3(xyz)
        xy = a[..., :2] - self.centre(a[..., 2])
        raw = 0.5 - np.arctan2(xy[..., 1], xy[..., 0]) / TWO_PI
        phase, turns = winding(self.to_spiral(a), self.dr)
        return phase + np.rint(turns - raw) + raw


def winding(spiral: np.ndarray, dr: float):
    """Return wrapped winding intercept and azimuth, both in turns."""
    s = points3(spiral)
    t = np.arctan2(s[..., 1], s[..., 2]) / TWO_PI % 1.0
    return np.hypot(s[..., 1], s[..., 2]) / dr - t, t
