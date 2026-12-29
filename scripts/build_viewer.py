"""Embed the prespecified figures and optional continuous strip for offline comparison."""

import argparse
import base64
import json
from pathlib import Path

from PIL import Image


def webp(path, expected=None):
    with Image.open(path) as img:
        if img.format != "WEBP" or (expected is not None and img.size != expected):
            raise ValueError(f"Unexpected image geometry at {path}: {img.size}")
        img.load()
    return "data:image/webp;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def build(figures, strip, out, plane=None):
    rows = json.loads((figures / "regions.json").read_text())
    if [r["region"] for r in rows] != list(range(1, 11)):
        raise ValueError("All ten ordered regions are required")
    for row in rows:
        row["image"] = webp(figures / f"region-{row['region']:02d}.webp", (1800, 1362))
    data = {"regions": rows}
    if strip:
        info = json.loads((strip / "strip.json").read_text())
        data["strip"] = info
        for arm in ("reference", "refined"):
            info[arm] = webp(strip / f"{arm}.webp", (6209, 1537))
            for section in info["sections"]:
                section[arm] = webp(strip / f"xy-{section['station']:02d}-{arm}.webp")
    if plane:
        info = json.loads((plane / "plane.json").read_text(encoding="utf8"))
        if (info["x"], info["y"], info["z"]) != ([512, 3328], [1024, 3200], 3180) or len(
            info["columns"]
        ) != 12:
            raise ValueError("Unknown XY plane")
        if any(len(info[arm]["xy"]) != 6209 for arm in ("reference", "refined")):
            raise ValueError("Incomplete XY intersections")
        info["image"] = webp(plane / "scan.webp", (2816, 2176))
        data["plane"] = info
    template = (Path(__file__).resolve().parents[1] / "viewer/compare.html").read_text(
        encoding="utf8"
    )
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    if template.count("__ASSETS__") != 1:
        raise ValueError("Malformed viewer template")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("__ASSETS__", encoded), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figures", type=Path, default=Path("figures"))
    p.add_argument("--strip", type=Path)
    p.add_argument("--plane", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/compare.html"))
    args = p.parse_args()
    build(args.figures, args.strip, args.out, args.plane)
