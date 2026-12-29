"""Obtain, verify or compile the minimal trusted Villa evaluation subset.

Downloading never executes the downloaded files. Read them first. Build is
a separate explicit command that invokes a local C++ compiler. The complete
upstream repository at the same commit is an alternative to --download.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

from spiral_refine.data import Entry, _fetch
from spiral_refine.fr20 import digest

REV = "0bddf2757ea1e97572e86d06d448d8e4a7e207b3"
BASE = f"https://raw.githubusercontent.com/ScrollPrize/villa/{REV}/spiral-fitting/"
INPUTS = json.loads(Path(__file__).with_name("villa-files.json").read_text(encoding="utf8"))


class VillaFile(Entry):
    @property
    def url(self):
        return BASE + self.name


def verify(root, download=False):
    for name, (size, sha) in INPUTS.items():
        p = root / name
        if download:
            _fetch(root, VillaFile(name, "villa", size, sha))
        if p.stat().st_size != size or digest(p) != sha:
            raise ValueError(f"Source differs at {name}. Use revision {REV} with LF endings.")
    print(f"Verified {len(INPUTS)} sources from ScrollPrize/villa at {REV}.")


def build(root):
    import nanobind

    win = sys.platform == "win32"
    if win and sysconfig.get_platform() != "win-amd64":
        raise RuntimeError("Use 64-bit x86 CPython on Windows.")
    if not (win or sys.platform.startswith("linux")):
        raise RuntimeError("Use Villa's build instructions for other platforms.")
    src = root / "cpp/spiral_sampling.cpp"
    dest = root / "vc_spiral"
    dest.mkdir(exist_ok=True)
    suffix = ".pyd" if win else sysconfig.get_config_var("EXT_SUFFIX")
    target = dest / ("spiral_sampling" + suffix)
    if target.exists():
        raise FileExistsError(f"Refusing to replace {target}")
    nb = Path(nanobind.__file__).parent
    if win:
        cc = [sys.executable, "-m", "ziglang", "c++", "-target", "x86_64-windows-gnu"]
        libs = [
            str(
                Path(sys.base_prefix)
                / "libs"
                / f"python{sys.version_info.major}{sys.version_info.minor}.lib"
            )
        ]
    else:
        cc = shlex.split(os.environ.get("CXX", "g++")) + ["-fPIC", "-fvisibility=hidden"]
        libs = []
    cc += [
        "-O2",
        "-std=c++17",
        "-DNDEBUG",
        "-D_USE_MATH_DEFINES",
        "-DNB_STATIC",
        "-I" + str(nb / "include"),
        "-I" + str(nb / "ext/robin_map/include"),
        "-I" + sysconfig.get_paths()["include"],
    ]
    with tempfile.TemporaryDirectory(dir=dest) as wd:
        objs = []
        for source in (nb / "src/nb_combined.cpp", src):
            print("Compiling", source.name, flush=True)
            obj = source.stem + ".o"
            subprocess.run([*cc, "-c", str(source), "-o", obj], cwd=wd, check=True)
            objs.append(obj)
        subprocess.run([*cc, "-shared", *objs, *libs, "-o", target.name], cwd=wd, check=True)
        (Path(wd) / target.name).rename(target)
    print("Built", target.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/villa-src"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--download", action="store_true", help="fetch only, then review the upstream sources"
    )
    mode.add_argument(
        "--build", action="store_true", help="compile verified Villa patch code locally"
    )
    a = p.parse_args()
    verify(a.root.resolve(), a.download)
    if a.build:
        build(a.root.resolve())
