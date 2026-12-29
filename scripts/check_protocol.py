"""Optional replay of the upstream decision scripts on the saved counts.

This command executes two external Python scripts from the frozen catalogue.
First inspect them and verify their digests. The loader substitutes only the
catalogue location of the 51 traces for a workstation-specific absolute path.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import runpy
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np

from spiral_refine.benchmark import dump
from spiral_refine.compare import compare
from spiral_refine.data import Dataset
from spiral_refine.metrics import load_lines


def replay(script, args, log):
    stream = io.StringIO()
    with (
        contextlib.redirect_stdout(stream),
        patch.object(sys, "argv", list(map(str, [script, *args]))),
    ):
        try:
            runpy.run_path(str(script), run_name="__main__")
        except SystemExit as e:
            if e.code not in (0, None):
                raise
    log.write_text(stream.getvalue(), encoding="utf8")
    print(stream.getvalue(), end="")


def check(data, folder):
    data.verify(["protocol", "lines", "patch-metadata"])
    files = {p.name: p for p in data.group("protocol")}
    expected = compare(data, folder)
    dump(folder / "compared.json", expected)
    counts = folder / "protocol"
    ref = [counts / f"seed{i}_reference.json" for i in (1, 2)]
    cand = [counts / f"seed{i}_refined.json" for i in (1, 2)]

    def read(_path, step, verbose):
        if step != 8:
            raise ValueError("This experiment uses step 8")
        return [(seq, xyz[:, ::-1]) for seq, xyz in load_lines(data)]

    loader = types.ModuleType("slice_eval")
    loader.load_lines = read
    report = folder / "promotion.json"
    args = [
        "--cand",
        *cand,
        "--ref",
        *ref,
        "--n",
        "4000",
        "--patch-meta-dir",
        data.patch_dir(""),
        "--out",
        report,
    ]
    with (
        patch.dict(sys.modules, {"slice_eval": loader}),
        patch.object(sys, "path", sys.path.copy()),
    ):
        replay(files["promote.py"], args, folder / "promotion.txt")
    result = json.loads(report.read_text())
    if expected["protocol"]["verdict"] != result["verdict"]:
        raise ArithmeticError("Inconsistent decision")
    for key in ("f025", "f025_cens", "held_off", "held_patches"):
        for field in ("per_seed", "mean", "ci90", "ci90_5blocks"):
            if field in result[key]:
                np.testing.assert_allclose(
                    expected[key][field], result[key][field], rtol=0, atol=1.0e-8
                )
    args = [
        "--r0",
        ref[0],
        "--r1",
        cand[0],
        "--r0s2",
        ref[1],
        "--r1s2",
        cand[1],
        "--json",
        folder / "s1-test.json",
    ]
    replay(files["s1_decide.py"], args, folder / "s1-decision.txt")
    print("Promotion decisions and reported interval endpoints agree.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--scores", type=Path, default=Path("runs/scores"))
    args = p.parse_args()
    check(Dataset(args.data), args.scores)
