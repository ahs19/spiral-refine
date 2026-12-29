"""Additional line and anchor check using the upstream S1 scoring functions.

First run --prepare, then review the downloaded third-party code before
running this script with a trusted Villa checkout on PYTHONPATH. The patch
metric is intentionally outside the scope of this independent check.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from spiral_refine.benchmark import dump
from spiral_refine.data import ROOT, Dataset, Entry, _fetch
from spiral_refine.fr20 import Z_BEGIN, Z_END, digest
from spiral_refine.metrics import load_lines

FOLDER = "eval/frozen_s1_scorer/"
FILES = {
    "slice_eval.py": (7068, "a7be8db31dda357eeb00ac44a05487495e4b819813d5430e55ef91ec23d70022"),
    "slice_eval_frozen.py": (
        6092,
        "efdb0db7e12161680a617d9963c4ec5119b2fa36e8ffbf5b2d7bd7d224d25282",
    ),
    "s1_score.py": (12476, "5b960e36606cbaecbae1194529b8a6c831445f4071abb7d620c6b1498fabca83"),
}


def prepare(root):
    for name, (size, sha) in FILES.items():
        print("Fetching", ROOT + FOLDER + name)
        _fetch(root, Entry(FOLDER + name, "upstream", size, sha))
    print("Inspect these three scripts before running the separate cross-check.")


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def check(data, seed, correction, out):
    import torch
    from check_villa import original, villa_module

    from spiral_refine.correction import Correction
    from spiral_refine.villa import VillaTransform

    folder = data.root / FOLDER
    for file, (_, sha) in FILES.items():
        if digest(folder / file) != sha:
            raise ValueError(f"Unexpected upstream code in {file}")
    data.verify(["axis", "lines", "fibres", "anchors"])
    fsc = villa_module()
    model = original(data, seed)
    t = model.get_slice_to_spiral_transform()
    field = Correction.load(correction)
    corrected = VillaTransform(t, field, data.checkpoint(seed))
    ck = {"z_begin": Z_BEGIN, "z_end": Z_END}
    env = {
        "WORK_ROOT": str(folder.resolve()),
        "SPIRAL_ROOT": str(Path(fsc.__file__).resolve().parent),
    }
    with (
        tempfile.TemporaryDirectory() as td,
        patch.dict(os.environ, env),
        patch.object(sys, "path", sys.path.copy()),
        patch.dict(sys.modules, {}),
        torch.inference_mode(),
    ):
        source = load_module(folder / "slice_eval.py")
        frozen = load_module(folder / "slice_eval_frozen.py")
        scorer = load_module(folder / "s1_score.py")
        source.D = td
        axis = Path(td) / "dataset/umbilicus.json"
        axis.parent.mkdir()
        shutil.copyfile(data.file("axis"), axis)
        lines = source.load_lines(str(data.group("lines")[0].parent), 8, verbose=False)
        if len(lines) != 51:
            raise ValueError("Unexpected upstream line set")
        for (seq, p), (key, xyz) in zip(lines, load_lines(data), strict=True):
            if seq != key:
                raise ValueError("Unexpected line order")
            np.testing.assert_array_equal(p, xyz[:, ::-1])
        # Only replace model acquisition. Keep the original score functions,
        # time-independent masks, angle operations, thresholds and pooling.
        frozen.load_checkpoint_cpu = lambda *_: ck
        report = {
            "seed": seed,
            "torch": str(torch.__version__),
            "correction_sha256": digest(correction),
            "loader_match": True,
            "upstream": {name: s for name, (_, s) in FILES.items()},
        }
        for name, transform in (("reference", t), ("refined", corrected)):
            print("Frozen lines and anchors", seed, name, flush=True)
            bridge = SimpleNamespace(
                get_slice_to_spiral_transform=lambda transform=transform: transform,
                get_dr_per_winding=model.get_dr_per_winding,
            )
            frozen.fsc = SimpleNamespace(
                Path=Path,
                _checkpoint_config=lambda c: {},
                _build_model=lambda *args, bridge=bridge: bridge,
            )
            rows = scorer.slice_window(td, lines, ck, -1e9, 1e9)
            if rows["outside"] or rows["lines_f025"] != 51:
                raise ValueError("Unexpected scoring population")
            rec = {"lines": rows}
            for group in ("fibres", "anchors"):
                records = json.loads(data.file(group).read_text(encoding="utf8"))
                rec[group] = scorer.score_anchors(
                    records, (transform, float(model.get_dr_per_winding())), ck
                )
            report[name] = rec
            print(rows["f025"], rows["jumps_per_1k"], rec["fibres"]["equal_fiber_off_rate"])
        # Normalize numpy scalar names and booleans before writing JSON.
        dump(
            out / f"frozen{seed}.json",
            json.loads(json.dumps(report, default=lambda x: x.item(), allow_nan=False)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--correction", type=Path)
    parser.add_argument("--seed", type=int, choices=(1, 2))
    parser.add_argument("--out", type=Path, default=Path("runs/diagnostics"))
    args = parser.parse_args()
    if args.prepare:
        prepare(args.data)
    elif args.seed and args.correction:
        check(Dataset(args.data), args.seed, args.correction, args.out)
    else:
        parser.error("Use --prepare alone or specify --seed and --correction")
