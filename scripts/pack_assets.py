"""Package exactly the checked atlas or strip files, licences and checksums."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

LICENCES = ("LICENSE", "LICENSE-VILLA", "DATA-LICENSE.md")
MESH = ("meta.json", "x.tif", "y.tif", "z.tif")
START = """# PHerc0332 • 20251211183505 • FR20 seed 1

Derived Vesuvius Challenge data, Scroll Prize, Inc. and contributors, CC BY-NC 4.0.
See DATA-LICENSE.md for attribution and terms. See the tagged source and detailed
instructions at https://github.com/ahs19/spiral-refine/releases/tag/v0.1.1.

TIFXYZ coordinates are float32 at full-resolution level 0, with -1 for a missing
vertex. Divide by four to work at level 2. Each L2 voxel measures 9.596 µm.
These are proposed surfaces. There is no verified layer identity or recovered text.
Check the CT before using any region. The SHA256SUMS file covers this archive's
contents, excluding the checksum list itself.
"""
READ = {
    "atlas": """The atlas/ folder contains 19 L0 TIFXYZ directories in order and index.json.
Use the mesh directory itself in a compatible reader. Adjacent tiles share exactly
one column. Keep one copy of a shared column if stitching. Columns move inwards
from turn 57.499 to 11.501. Rows follow spiral z from 920 through 8136. Spacing
is nominally eight L2 voxels. Missing vertices reflect a shell and geometry screen.
In v0.1.1 the four corners of each cell in a confirmed triangle contact were
also masked on both sides of the contact. Keep only cells with four valid corners.
Do not bridge holes. See index.json for counts and docs/contacts.md in the source
for the method. The field was already applied. Do not run the move command a second time.
""",
    "strip": """The strip/ folder includes reference.tifxyz and refined.tifxyz. Both have
1,553 columns and 385 rows. Move the reference mesh only, using the complete
seed1.npz in level 0. The refined mesh is the expected result.

The paired PNGs contain rounded three-sample mean CT intensity on common support,
without a contrast stretch. Displacement is unsigned 16-bit in 0.001 L2 voxels.
The WebPs use the same 35 to 182 window for both fits. The xy files show twelve
rotated local XY slices through the vicinity of each selected station. The surfaces
have a nominal L2 step of one for display and four for mesh vertices.

The plane/ folder shows one unrotated slice at z 3180. scan.png is the original
intensity crop. Coordinates in plane.json are L2 (x, y) pixel centres in the
uncropped scan. Subtract (512, 1024) to index this raster. Each polyline has one
point per dense strip column. The two endpoints belong to successive windings.
""",
}


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def sources(runs, kind):
    if kind == "atlas":
        p = runs / "atlas/index.json"
        index = load(p)
        tiles = index["tiles"]
        mask = index.get("contact_mask")
        if (
            not mask
            or mask["retained_quads"] != index["valid_quads"]
            or mask["retained_quads"] + mask["quads_removed"] != mask["input_quads"]
            or sum(t["valid_quads"] for t in tiles) != index["valid_quads"]
            or sum(t["contact_quads_removed"] for t in tiles) != mask["quads_removed"]
        ):
            raise ValueError("Missing or inconsistent atlas contact screen")
        if len(tiles) != 19:
            raise ValueError("Expected the released 19-tile band")
        yield "atlas/index.json", p, None
        for i, t in enumerate(tiles, 1):
            name = f"PHerc0332-s1-{i:02d}"
            if t["directory"] != name or set(t["sha256"]) != set(MESH):
                raise ValueError("Unexpected atlas member")
            for f in MESH:
                yield f"atlas/{name}/{f}", p.parent / name / f, t["sha256"][f]
    elif kind == "strip":
        arms = ("reference", "refined")
        names = {"common-mask.png", "ct-chunks.json", "displacement.png"}
        names.update(f"{k}.{ext}" for k in arms for ext in ("webp", "png"))
        names.update(f"{k}.tifxyz/{f}" for k in arms for f in MESH)
        names.update(f"xy-{i:02d}-{k}.webp" for k in arms for i in range(1, 13))
        for sub, files in (
            ("strip", names),
            ("plane", {"ct-chunks.json", "scan.png", "scan.webp"}),
        ):
            p = runs / sub / f"{sub}.json"
            record = load(p)["sha256"]
            if set(record) != set(files):
                raise ValueError(f"Unexpected {sub} member")
            yield f"{sub}/{p.name}", p, None
            for f in sorted(files):
                yield f"{sub}/{f}", p.parent / f, record[f]


def package(runs, kind, out):
    top = f"PHerc0332-{kind}/"
    sums = {}
    out.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(out, "x") as archive:

        def add(name, data, sha=None):
            actual = hashlib.sha256(data).hexdigest()
            if sha and sha != actual:
                raise ValueError(f"Digest mismatch at {name}")
            if name in sums:
                raise ValueError("Duplicate archive member")
            z = ZipInfo(top + name, (2026, 12, 29, 0, 0, 0))
            z.create_system = 3
            z.external_attr = 0o100644 << 16
            archive.writestr(z, data, compress_type=ZIP_DEFLATED, compresslevel=5)
            sums[name] = actual

        add("README.md", (START + "\n" + READ[kind]).encode())
        for f in LICENCES:
            add(f, Path(f).read_bytes())
        for name, path, expected in sources(runs, kind):
            add(name, path.read_bytes(), expected)
        add("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in sums.items()).encode())
    with ZipFile(out) as archive:
        if len(archive.namelist()) != len(sums):
            raise ValueError("Archive member count mismatch")
        for k, v in sums.items():
            if hashlib.sha256(archive.read(top + k)).hexdigest() != v:
                raise ValueError(f"Invalid archived data in {k}")
    print(out.name, len(sums), "checked files", out.stat().st_size, "bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset", choices=list(READ))
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    package(a.runs, a.asset, a.out)
