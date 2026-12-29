"""Inference adapter for the Villa spiral fitter. PyTorch is optional.

The upstream transform takes scan ZYX and returns ideal spiral ZYX. Only
the correction uses XYZ. The adapter leaves the model's weights untouched
and returns tensors to their original device.
"""

from __future__ import annotations

from pathlib import Path

from .correction import Correction
from .fr20 import CHECKPOINTS, digest


def _move(tensor, field, inverse=False):
    import torch

    if not torch.is_tensor(tensor) or tensor.ndim < 1 or tensor.shape[-1] != 3:
        raise ValueError("Expected a PyTorch tensor of shape (..., 3)")
    if tensor.dtype != torch.float32 or tensor.requires_grad:
        raise ValueError("Use float32 tensors without gradients for inference")
    zyx = tensor.cpu().numpy()
    moved = field.apply(zyx[..., ::-1], inverse=inverse)
    return torch.from_numpy(moved[..., ::-1].copy()).to(tensor.device)


class VillaTransform:
    """Apply a matching correction to an existing Villa transform.

    This implements the call and .inv(points) interfaces used to assess
    fits and export surfaces. It is not a Pyro transform for training.
    """

    def __init__(self, transform, field: Correction, checkpoint: str | Path):
        if not field.source_sha256 or digest(Path(checkpoint)) != field.source_sha256:
            raise ValueError("Correction requires the matching FR20 checkpoint")
        if field.source_sha256 in CHECKPOINTS.values():
            field.require_full()
        self.transform = transform
        self.field = field

    def __call__(self, scan_zyx):
        import torch

        with torch.inference_mode():
            return self.transform(_move(scan_zyx, self.field))

    def inv(self, spiral_zyx):
        import torch

        if (
            not torch.is_tensor(spiral_zyx)
            or spiral_zyx.ndim < 1
            or spiral_zyx.shape[-1] != 3
            or spiral_zyx.requires_grad
            or spiral_zyx.dtype != torch.float32
        ):
            raise ValueError("Use float32 points (..., 3) without gradients for inference")
        with torch.inference_mode():
            return _move(self.transform.inv(spiral_zyx), self.field, inverse=True)
