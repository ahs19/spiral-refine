"""Optional second evaluation using Villa's original PyTorch transform on CPU.

Run with ScrollPrize/villa 0bddf2757's spiral-fitting/ on PYTHONPATH, in its
own environment with this package installed. Do not run untrusted code.
No checkpoint pickle or optimiser state is loaded. The ten verified arrays
are the same in-memory model weights as in the main experiment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from spiral_refine.benchmark import as_protocol, dump, evaluate, reference_check
from spiral_refine.correction import Correction
from spiral_refine.data import SCORE, Dataset
from spiral_refine.fr20 import CHECKPOINTS, Z_BEGIN, Z_END, _read_tensors, digest
from spiral_refine.metrics import Patches, load_lines
from spiral_refine.villa import VillaTransform

# Geometry fields of the two checkpoint configs. The remaining fields only
# affect training, logging, loader paths or the default export.
FIELDS = {
    "model_num_flow_integration_steps": 3,
    "model_flow_integration_solver": "rk4",
    "model_num_flow_stages": 2,
    "model_flow_bounds_z_margin": 160,
    "model_flow_bounds_radius": 2000,
    "model_flow_voxel_resolution": 20,
    "model_flow_field_type": "bspline_cylindrical",
    "model_flow_field_direct_lr": True,
    "model_gap_expander_logit_resolution": 24,
    "model_gap_expander_num_windings": 70,
    "model_gap_expander_capacity_windings": 70,
    "model_gap_expander_lr_scale": 0.3,
    "model_gap_expander_min_gap": 1.0,
    "model_gap_expander_softplus_bias": 4.0,
    "model_linear_z_resolution": 48,
    "model_initial_dr_per_winding": 20.0,
}
KEYS = (
    "dr_per_winding_logit",
    "linear_logits",
    "flow_field._lr_num_phi",
    "flow_field._hr_num_phi",
    "flow_field._lr_offsets",
    "flow_field._hr_offsets",
    "flow_field.flows.0",
    "flow_field.flows.1",
    "gap_expander_params.logits",
    "gap_expander_params.winding_first_logit_idx",
)


def villa_module():
    # In PyTorch 2.16, jit.script is absent. Load the decorated functions
    # eagerly in this optional checker, then restore the original namespace.
    if hasattr(torch.jit, "script"):
        import flatten_spiral_checkpoint as fsc
    else:
        from unittest.mock import patch

        with patch.object(torch.jit, "script", lambda fn: fn, create=True):
            import flatten_spiral_checkpoint as fsc
    return fsc


def original(data, seed):
    fsc = villa_module()

    path = data.checkpoint(seed)
    if digest(path) != CHECKPOINTS[seed]:
        raise ValueError("Expected the complete published FR20 checkpoint")
    state = {
        key: torch.from_numpy(v.copy()) for key, v in zip(KEYS, _read_tensors(path), strict=True)
    }
    key = "gap_expander_params.logits"
    state[key] = state[key][None, None]
    ck = {
        "z_begin": Z_BEGIN,
        "z_end": Z_END,
        "spiral_outward_sense": "ACW",
        "spiral_and_transform": state,
    }
    return fsc._build_model(ck, FIELDS, data.file("axis"), torch.device("cpu"))


class Wrapper:
    """Bridge XYZ numpy arrays and ZYX PyTorch tensors for a second score."""

    def __init__(self, transform, dr):
        self.transform = transform
        self.dr = float(dr)

    def to_spiral(self, xyz):
        p = torch.tensor(xyz[:, ::-1].copy(), dtype=torch.float32)
        return torch.cat([self.transform(q) for q in p.split(20000)]).numpy()

    def to_scan(self, sp):
        p = torch.tensor(sp, dtype=torch.float32)
        return torch.cat([self.transform.inv(q) for q in p.split(20000)]).numpy()[:, ::-1].copy()


@torch.inference_mode()
def run(data, seed, source, out):
    import json

    data.verify([*SCORE, "anchors"])
    model = original(data, seed)
    dr = model.get_dr_per_winding()
    base = model.get_slice_to_spiral_transform()
    other = VillaTransform(base, Correction.load(source), data.checkpoint(seed))
    lines = load_lines(data)
    anchors = json.loads(data.file("anchors").read_text())
    held = json.loads(data.file("fibres").read_text())
    patches = Patches.read(data)
    for name, transform in (("reference", base), ("refined", other)):
        print(f"Scoring Villa transform {name}, seed {seed}", flush=True)
        score = evaluate(Wrapper(transform, dr), lines, held, anchors, patches)
        if name == "reference":
            path = next(p for p in data.group("scores") if f"s{seed}" in p.parts)
            score["minus_published"] = reference_check(score, json.loads(path.read_text()))
        score.update(
            seed=seed,
            arm=name,
            checkpoint_sha256=CHECKPOINTS[seed],
            correction_sha256=None if name == "reference" else digest(source),
            implementation="Villa 0bddf2757 on CPU with spiral-refine scorer",
            torch_version=str(torch.__version__),
        )
        filename = f"seed{seed}_{name}.json"
        dump(out / filename, score)
        dump(out / "protocol" / filename, as_protocol(score))
        print(
            score["lines"]["all"], score["patches"]["fraction"], score["fibres"]["off"], flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--seed", choices=(1, 2), type=int, required=True)
    p.add_argument("--correction", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/villa"))
    args = p.parse_args()
    run(Dataset(args.data), args.seed, args.correction, args.out)
