"""Build a source-only, single-example ZIP from a reviewed checkout."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

FILES = (
    "LICENSE",
    "LICENSE-VILLA",
    "DATA-LICENSE.md",
    "requirements-demo.txt",
)
MODULES = (
    "__init__",
    "benchmark",
    "correction",
    "ct",
    "data",
    "demo",
    "fr20",
    "gallery",
    "metrics",
    "portable",
    "surface",
)


def package(target, image):
    names = list(FILES) + [f"spiral_refine/{m}.py" for m in MODULES]
    example = "examples/region-04"
    names.extend(f"{example}/{name}" for name in ("README.md", "demo.json", "region-only.npz"))
    for sub in ("reference", "expected"):
        names.extend(f"{example}/{sub}/{f}" for f in ("x.tif", "y.tif", "z.tif", "meta.json"))
    root = "spiral-refine-demo/"
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=6) as z:
        inventory = []

        def add(rel, data):
            # Consistent POSIX entry names, modes and timestamps on every OS.
            info = ZipInfo(root + rel, date_time=(2026, 12, 29, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)
            inventory.append(hashlib.sha256(data).hexdigest() + "  " + rel)

        for rel in names:
            add(rel, Path(rel).read_bytes())
        header = """# Spiral refinement for PHerc0332

This self-contained example moves a real papyrus surface from a published Vesuvius Challenge fit and verifies all 20,453 vertices. It does not train a model or read text. The included CT comparison uses a denser sampling of the same region. The authors used OpenAI Codex to develop and test the method.

Use a fresh Python 3.10 or newer environment. From this folder run

    python -m pip install -r requirements-demo.txt
    python -m spiral_refine.demo --out runs/example

A successful run prints “Verified both directions”. It writes the moved mesh to runs/example. Pick a new output directory for a second run. No compiler, online account or scan download is required. No requests are made during the demo.

See examples/region-04/README.md for the units and licence. The implementation uses the MIT licence. The data and derived example are for noncommercial use under CC BY-NC 4.0. The example field is valid only for this surface.

"""
        add("START HERE.txt", header.encode("utf8"))
        add("comparison.webp", image.read_bytes())
        add("SHA256SUMS", ("\n".join(inventory) + "\n").encode("ascii"))
    with ZipFile(target) as saved:
        if saved.testzip() is not None:
            raise ValueError("Invalid archive")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--image", type=Path, default=Path("figures/region-04.webp"))
    p.add_argument("--out", type=Path, default=Path("spiral-refine-demo.zip"))
    args = p.parse_args()
    package(args.out, args.image)
