import numpy as np
import pytest

from spiral_refine.correction import Correction
from spiral_refine.fr20 import digest
from spiral_refine.villa import VillaTransform


class Affine:
    def __call__(self, p):
        return 2.0 * p + 3.0

    def inv(self, p):
        return (p - 3.0) / 2.0


def test_villa_matching_checkpoint(tmp_path):
    path = tmp_path / "test.ckpt"
    path.write_bytes(b"test")
    field = Correction(np.zeros((7, 7, 7, 3), np.int8), (0, 0, 0), 8, "9" * 64)
    with pytest.raises(ValueError, match="matching"):
        VillaTransform(Affine(), field, path)


def test_villa_axes_and_direction(tmp_path):
    torch = pytest.importorskip("torch")
    path = tmp_path / "test.ckpt"
    path.write_bytes(b"test")
    a = np.zeros((7, 7, 7, 3), np.int8)
    a[:] = [16, 32, -16]
    field = Correction(a, (0, 0, 0), 8, digest(path))
    transform = VillaTransform(Affine(), field, path)
    zyx = torch.tensor([[23.0, 26.0, 29.0], [19.0, 18.0, 24.0]])
    target = Affine()(zyx + torch.tensor([-1.0, 2.0, 1.0]))
    torch.testing.assert_close(transform(zyx), target)
    torch.testing.assert_close(transform.inv(target), zyx)
    with pytest.raises(ValueError, match="gradients"):
        transform(zyx.clone().requires_grad_(True))
    with pytest.raises(ValueError, match="float32"):
        transform.inv(zyx.double())
