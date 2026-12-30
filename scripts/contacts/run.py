"""Test non-incident contacts on pinned PHerc0332 release meshes."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import tifffile

RELEASE = "https://github.com/ahs19/spiral-refine/releases/download/v0.1.0/"
SHA = {
    "strip": "9b73565490bd37cc3a3a1af075aa20a75585b1883a4ff392a81091addc4d358f",
    "atlas": "50705e26b0153683811bf8d30029f31a73d6dd9379fb9ebf5d31d427a2e4c26b",
}
STRIP_011 = "63551ef3dd5f4c98a449a92d810c119a38c951f619ec5837d95a3fb0f2ed250d"
SCALE = 4096
ARMS = ("reference", "refined", "atlas")
DEFAULT = Path(__file__).with_name("contacts.exe" if sys.platform == "win32" else "contacts")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verified_archive(path, kind):
    """Check the actual ZIP, keeping the original atlas and two strip versions distinct."""
    checksum = sha256(path)
    if kind == "strip" and checksum == STRIP_011:
        return checksum, RELEASE.replace("v0.1.0", "v0.1.1") + path.name
    if checksum != SHA[kind]:
        expected = "v0.1.0 or v0.1.1 strip" if kind == "strip" else "v0.1.0 unscreened atlas"
        raise ValueError(f"Expected the unmodified {expected} ZIP")
    return checksum, RELEASE + path.name


def block(archive, path):
    t = [tifffile.imread(io.BytesIO(archive.read(f"{path}/{a}.tif"))) for a in "xyz"]
    if any(z.dtype != np.float32 or z.ndim != 2 for z in t):
        raise TypeError("Expected float32 TIFF planes")
    v = np.stack(t, axis=-1)
    missing = np.all(v == -1, axis=-1)
    v[missing] = 0
    scaled = v.astype(np.float64) * SCALE
    if not np.isfinite(v).all() or scaled.min() < 0 or scaled.max() >= 2**30:
        raise ValueError("Coordinates outside the certified range")
    u = scaled.astype(np.int32)
    if not np.array_equal(u.astype(np.float64) / SCALE, v):
        raise ValueError("Conversion would round a coordinate")
    u[missing] = -1
    return u


def mesh(archive, arm):
    if arm != "atlas":
        u = block(archive, f"PHerc0332-strip/strip/{arm}.tifxyz")
        if u.shape != (385, 1553, 3) or np.any(u < 0):
            raise ValueError("Unexpected strip support")
        return u, 595968, 0

    root = "PHerc0332-atlas/atlas"
    index = json.loads(archive.read(root + "/index.json"))
    if (index["rows"], index["columns"], len(index["tiles"])) != (903, 23901, 19):
        raise ValueError("Unexpected atlas shape")
    grid = np.empty((903, 23901, 3), np.int32)
    stop = 0
    for i, row in enumerate(index["tiles"]):
        a, b = row["start"], row["stop"]
        if a != (stop - 1 if i else 0) or b <= a + 1:
            raise ValueError("Unexpected tile order or seam width")
        u = block(archive, root + "/" + row["directory"])
        if u.shape != (903, b - a, 3):
            raise ValueError("Unexpected tile dimensions")
        if i and not np.array_equal(grid[:, a], u[:, 0]):
            raise ValueError("Seam mismatch")
        grid[:, a:b] = u
        stop = b
    if stop != grid.shape[1]:
        raise ValueError("Missing final columns")
    return grid, 20595313, 18


def invoke(exe, shape, alt, z_span, binary, hits):
    h, w, _ = shape
    cmd = [
        str(exe.resolve()),
        str(h),
        str(w),
        str(alt),
        str(z_span),
        str(binary),
        str(hits),
    ]
    job = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if job.returncode:
        raise ValueError(job.stderr.strip() or f"Backend exit {job.returncode}")
    return json.loads(job.stdout)


def face(id_, width, alt):
    row, col = divmod(id_ // 2, width)
    half = id_ % 2
    corners = [(row, col), (row, col + 1), (row + 1, col), (row + 1, col + 1)]
    splits = [((0, 1, 2), (3, 2, 1)), ((1, 3, 0), (2, 0, 3))]
    return [corners[k] for k in splits[alt][half]]


def audit(exe, archive_dir, out, arm, span):
    kind = "atlas" if arm == "atlas" else "strip"
    f = archive_dir / f"PHerc0332-{kind}.zip"
    checksum, url = verified_archive(f, kind)
    with zipfile.ZipFile(f) as archive:
        xyz, expected, seams = mesh(archive, arm)
    ok = xyz[..., 0] >= 0
    quads = int((ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]).sum())
    if expected != quads:
        raise ValueError("Unexpected number of supported quads")
    rows, columns = ok.shape
    results = {
        "scan": "PHerc0332 20251211183505",
        "mesh": arm,
        "asset": url,
        "asset_sha256": checksum,
        "rows": rows,
        "columns": columns,
        "valid_vertices": int(ok.sum()),
        "seams_merged": seams,
        "integer_units_per_L0": SCALE,
        "z_slab_L0": span,
        "exact_round_trip": True,
        "diagonals": {},
    }
    if not 1 <= span <= 8192:
        raise ValueError("Choose a slab width between 1 and 8192 L0 voxels")
    if (out / f"{arm}.json").exists():
        raise FileExistsError("Use a new output directory")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        binary = Path(tmp) / "mesh.bin"
        xyz.tofile(binary)
        for alt, name in enumerate(("top_right_to_bottom_left", "top_left_to_bottom_right")):
            print(f"{arm}   {name}   {quads:,} quads", flush=True)
            hits = Path(tmp) / f"pairs-{alt}.tsv"
            values = invoke(exe, xyz.shape, alt, SCALE * span, binary, hits)
            if values["quads"] != quads or values["triangles"] != 2 * quads or values["zero_area"]:
                raise ValueError("Backend count mismatch")
            # Retain a deterministic record even when both diagonals give no contacts.
            pairs = sorted(tuple(map(int, s.split())) for s in hits.read_text().splitlines())
            if len(pairs) != values["nonincident_contacts"] or len(set(pairs)) != len(pairs):
                raise ValueError("Unexpected number of unique contact pairs")
            values["triangle_id_pairs"] = pairs
            values["example_faces"] = []
            for pair in pairs[:5]:
                cells = [face(idx, columns, alt) for idx in pair]
                coords = [[(xyz[r, c] / SCALE).tolist() for r, c in tri] for tri in cells]
                values["example_faces"].append({"indices_rc": cells, "vertices_L0": coords})
            results["diagonals"][name] = values
            print(
                f"  tested {values['tested_pairs']:,} non-incident pairs, {len(pairs)} contacts",
                flush=True,
            )
    (out / f"{arm}.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe", type=Path, default=DEFAULT)
    p.add_argument("--assets", type=Path, required=True, help="Directory holding downloaded ZIPs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mesh", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--span", type=int, default=384, help="Slab width in L0 voxels")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for arm in args.mesh:
        audit(args.exe, args.assets, args.out, arm, args.span)
