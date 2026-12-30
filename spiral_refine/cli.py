"""Command line for a reproducible CPU fit, paired evaluation and export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .benchmark import benchmark, dump
from .compare import compare
from .correction import Correction, Refined
from .data import FIT, SCORE, Dataset, entries, fetch_correction
from .fr20 import FR20
from .surface import Shell, Window, export_window, move_surface


def groups_for(task, seeds):
    groups = {
        "fit": FIT,
        "score": (*SCORE, "anchors"),
        "compare": ("patch-metadata",),
        "export": ("axis", "shell"),
        "development": ("dev-patches",),
        "protocol": ("protocol",),
        "all": (*FIT, *SCORE, "patch-metadata", "shell"),
    }
    selection = set(groups[task])
    if task in ("fit", "score", "export", "all"):
        selection.update(f"checkpoint{s}" for s in seeds)
    return sorted(selection)


def parser():
    root = argparse.ArgumentParser(prog="spiral-refine", description=__doc__)
    root.add_argument("--version", action="version", version=__version__)
    sub = root.add_subparsers(required=True, dest="cmd")
    sub.add_parser("catalogue", help="list pinned input groups and byte counts")

    def dataset(p):
        p.add_argument(
            "--data", type=Path, default=Path("data"), help="cache root for public inputs"
        )

    def seed(p):
        p.add_argument("--seed", type=int, choices=[1, 2], required=True)

    def correction(p, required=False):
        p.add_argument(
            "--correction", type=Path, required=required, help="fitted coefficient archive (.npz)"
        )

    def level(p):
        p.add_argument(
            "--level",
            type=int,
            choices=[0, 2],
            required=True,
            help="mesh coordinate scale, full scan (0) or fit (2)",
        )

    for cmd, help_ in [
        ("fetch", "resume and verify public inputs"),
        ("verify", "recheck cached inputs, offline"),
    ]:
        p = sub.add_parser(cmd, help=help_)
        dataset(p)
        p.add_argument(
            "--for",
            choices=["fit", "score", "compare", "export", "all", "development", "protocol"],
            dest="task",
            required=True,
            help="all covers fit, score, compare and mesh export",
        )
        p.add_argument("--seeds", type=int, nargs="+", choices=[1, 2], default=[1])
        if cmd == "fetch":
            p.add_argument("--jobs", type=int, choices=range(1, 7), default=3)
            p.add_argument(
                "--dry-run", action="store_true", help="report sizes without network requests"
            )
    p = sub.add_parser(
        "coefficients", help="fetch a digest-checked v0.1.1 correction (CC BY-NC 4.0)"
    )
    seed(p)
    p.add_argument("--out", type=Path, default=Path("runs"))
    p = sub.add_parser("fit", help="fit one correction on CPU")
    dataset(p)
    seed(p)
    p.add_argument("--work", type=Path, default=Path("runs/cache"))
    p.add_argument("--out", type=Path, required=True, help="new .npz path")
    p = sub.add_parser("score", help="re-score one reference and optionally its correction")
    dataset(p)
    seed(p)
    correction(p)
    p.add_argument("--out", type=Path, default=Path("runs/scores"))
    p = sub.add_parser("compare", help="compute paired spatial bootstrap intervals for both seeds")
    dataset(p)
    p.add_argument("--scores", type=Path, default=Path("runs/scores"))
    p.add_argument("--out", type=Path, default=Path("runs/comparison.json"))
    p = sub.add_parser("export", help="sample a region into a new TIFXYZ mesh")
    dataset(p)
    seed(p)
    level(p)
    correction(p)
    p.add_argument(
        "--turns",
        type=float,
        required=True,
        help="centre in spiral turns, including angular fraction",
    )
    p.add_argument("--z", type=float, required=True, help="centre in L2 spiral z")
    p.add_argument("--width", type=int, default=181, help="columns of vertices")
    p.add_argument("--height", type=int, default=113, help="rows of vertices")
    p.add_argument("--step", type=float, default=4.0, help="nominal vertex spacing in L2 voxels")
    p.add_argument("--out", type=Path, required=True, help="new TIFXYZ directory")
    p = sub.add_parser("move", help="correct an existing, matching FR20 TIFXYZ mesh offline")
    level(p)
    correction(p, True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument(
        "--seed",
        type=int,
        choices=(1, 2),
        help="confirm a verified FR20 reference seed when source metadata is missing",
    )
    p.add_argument("--out", type=Path, required=True)
    return root


def progress(msg):
    print(msg, flush=True)


def report_mesh(info):
    print(json.dumps(info, indent=2))
    print(
        "This export has not been checked for self-intersections. Coarse sampling can "
        "cause crossings. Check it with scripts/contacts/mesh.py before use. "
        "https://github.com/ahs19/spiral-refine/blob/v0.1.2/docs/contacts.md",
        file=sys.stderr,
    )


def run(args):
    if args.cmd == "catalogue":
        for key in sorted({e.group for e in entries()}):
            items = [e for e in entries() if e.group == key]
            print(f"{key:<19s} {len(items):>5,} files  {sum(e.size for e in items):>15,} bytes")
        return
    if args.cmd == "coefficients":
        print("Verified", fetch_correction(args.out, args.seed))
        return
    if args.cmd == "move":
        info = move_surface(
            args.source,
            args.out,
            Correction.load(args.correction).require_full(),
            level=args.level,
            seed=args.seed,
        )
        report_mesh(info)
        return
    data = Dataset(args.data)
    if args.cmd in ("fetch", "verify"):
        groups = groups_for(args.task, args.seeds)
        if args.cmd == "verify":
            data.verify(groups)
            print("All selected inputs passed SHA-256 verification.")
        elif args.dry_run:
            items = data.select(groups)
            print(f"{len(items):,} files, {sum(e.size for e in items):,} bytes if uncached.")
        else:
            data.fetch(groups, args.jobs, progress)
    elif args.cmd == "fit":
        from .fit import fit

        if (
            args.out.suffix != ".npz"
            or args.out.exists()
            or args.out.with_suffix(".fit.json").exists()
        ):
            raise ValueError("Choose an unused .npz output path.")
        fit(data, args.seed, args.work, args.out, progress)
    elif args.cmd == "score":
        benchmark(data, args.seed, args.out, args.correction, progress)
    elif args.cmd == "compare":
        result = compare(data, args.scores)
        dump(args.out, result)
        print(json.dumps(result, indent=2))
    elif args.cmd == "export":
        region = Window(args.turns, args.z, args.width, args.height, args.step)
        model = FR20(data.checkpoint(args.seed), data.file("axis"))
        if args.correction:
            model = Refined(model, Correction.load(args.correction))
        info = export_window(args.out, model, region, Shell(data), args.level)
        report_mesh(info)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        run(args)
    except (ValueError, OSError, ArithmeticError, KeyError) as e:
        print(f"spiral-refine: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
