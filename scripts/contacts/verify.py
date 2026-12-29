"""Compare the final ZIP with its input and retest the delivered grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from combined import measure
from run import DEFAULT, SCALE, mesh, sha256
from screen import KEYS, REPLAY, ROOT, check_index, encode, make_mask, read_archive, read_fresh

from spiral_refine.surface import supported_quads


def load_delivery(path):
    with zipfile.ZipFile(path) as z:
        items = z.namelist()
        if len(items) != len(set(items)) or len(items) != 82:
            raise ValueError("Unexpected archive members")
        files = z.read("PHerc0332-atlas/SHA256SUMS").decode().splitlines()
        entries = {"PHerc0332-atlas/" + s[66:]: s[:64] for s in files}
        if set(entries) != set(items) - {"PHerc0332-atlas/SHA256SUMS"}:
            raise ValueError("Incomplete archive manifest")
        for name, expected in entries.items():
            if hashlib.sha256(z.read(name)).hexdigest() != expected:
                raise ValueError("Internal digest mismatch")
        info = json.loads(z.read(ROOT + "index.json"))
        check_index(info)
        for row in info["tiles"]:
            for key in KEYS:
                if entries[ROOT + row["directory"] + "/" + key] != row["sha256"][key]:
                    raise ValueError("Different mesh digests")
        delivered, _, seams = mesh(z, "atlas")
    return info, delivered, seams


def verify(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    info, xyz, seams = load_delivery(a.screened)
    if a.original:
        if a.report:
            raise ValueError("Use the recorded test with --original")
        old, previous = read_archive(a.original)
        report = json.loads(REPLAY.read_bytes())
    else:
        if not a.report:
            raise ValueError("Use --report with --source")
        old, previous = read_fresh(a.source)
        report = json.loads(a.report.read_bytes())
        if report["source_index_sha256"] != sha256(a.source / "index.json"):
            raise ValueError("Report mismatch")
    expected, summary = make_mask(previous, report)
    ok = xyz[..., 0] >= 0
    if info["contact_mask"] != summary or not np.array_equal(ok, expected):
        raise ValueError("Unexpected vertex changes")
    for start in range(0, xyz.shape[0], 32):
        rows = slice(start, start + 32)
        valid = ok[rows]
        if not np.array_equal(xyz[rows][valid], previous[rows][valid]):
            raise ValueError("The coordinates of an unmasked vertex changed")
    del previous, expected
    cells = supported_quads(ok)
    if old["valid_quads"] != summary["input_quads"]:
        raise ValueError("Input count mismatch")
    for original, t in zip(old["tiles"], info["tiles"], strict=True):
        start, stop = t["start"], t["stop"]
        if t["valid_quads"] != int(cells[:, start : stop - 1].sum()) or t["valid_vertices"] != int(
            ok[:, start:stop].sum()
        ):
            raise ValueError("Tile counts differ")
        if (
            t["shell_quads"] != original["shell_quads"]
            or t["removed_quads"] != t["shell_quads"] - t["valid_quads"]
            or t["contact_quads_removed"] != original["valid_quads"] - t["valid_quads"]
        ):
            raise ValueError("Tile coverage mismatch")
    if info["valid_quads"] != summary["retained_quads"] or info["opposing_triangle_normals"] != 0:
        raise ValueError("Surface metadata mismatch")
    print("Masks, shared columns and retained coordinates verified", flush=True)
    result = measure(a.exe, xyz, 384 * SCALE, a.out.parent)
    if (
        result["quads"] != summary["retained_quads"]
        or result["confirmed_pairs"] != 0
        or result["affected_quads"] != 0
        or result["quad_indices"]
        or result["triangle_id_pairs"]
    ):
        raise ValueError("Final mesh has remaining contacts or unexpected support")
    result.update(
        archive_sha256=sha256(a.screened),
        scan=info["scan"],
        matched_seams=seams,
        input_valid_quads=old["valid_quads"],
        z_slab_L0=384,
        retained_coordinates_unchanged=True,
        verified_archive_members=82,
        contact_mask=summary,
    )
    with a.out.open("xb") as fp:
        fp.write(encode(result))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--original", type=Path, help="Original v0.1.0 atlas archive")
    mode.add_argument("--source", type=Path, help="New unscreened local atlas directory")
    p.add_argument("--report", type=Path, help="Raw test report from --source")
    p.add_argument("--screened", type=Path, required=True, help="Final atlas archive")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exe", type=Path, default=DEFAULT)
    verify(p.parse_args())
