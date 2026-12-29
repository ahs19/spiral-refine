"""GCC/OpenMP on Linux, opt-in Zig on Windows, or the portable mesh tools."""

import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pybind11
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


class ZigBuild(build_ext):
    """Opt-in CPython x64 build. Compile serially to limit peak RAM."""

    def build_extension(self, ext):
        if sysconfig.get_platform() != "win-amd64":
            raise RuntimeError("SPIRAL_ZIG supports x64 Windows CPython only.")
        out = Path(self.get_ext_fullpath(ext.name))
        temp = Path(self.build_temp)
        for d in (temp, out.parent):
            d.mkdir(parents=True, exist_ok=True)
        cc = [
            sys.executable,
            "-m",
            "ziglang",
            "c++",
            "-target",
            "x86_64-windows-gnu",
            "-O2",
            "-std=c++17",
            "-DNDEBUG",
            "-fno-math-errno",
            "-ffp-contract=fast",
            "-I" + pybind11.get_include(),
            "-I" + sysconfig.get_paths()["include"],
        ]
        objects = []
        for src in ext.sources:
            obj = temp / (Path(src).stem + ".obj")
            subprocess.run([*cc, "-c", src, "-o", str(obj)], check=True)
            objects.append(str(obj))
        name = f"python{sys.version_info.major}{sys.version_info.minor}.lib"
        lib = Path(sys.base_prefix) / "libs" / name
        # Keep the import library, symbols and absolute build paths out of the wheel.
        target = temp / out.name
        subprocess.run([*cc, "-shared", *objects, str(lib), "-o", str(target)], check=True)
        target.replace(out)


zig = sys.platform == "win32" and os.environ.get("SPIRAL_ZIG") == "1"
portable = os.environ.get("SPIRAL_PORTABLE") == "1" or (sys.platform == "win32" and not zig)

parallel = os.environ.get("SPIRAL_OPENMP", "1" if sys.platform.startswith("linux") else "0") == "1"
omp = ["-fopenmp"] if parallel else []
extra = ["-march=native"] if os.environ.get("SPIRAL_NATIVE") == "1" else []
ext = Pybind11Extension(
    "spiral_refine._native",
    ["native/bind.cpp", "native/links.cpp", "native/spatial.cpp"],
    depends=["native/fr20.h", "native/warp.h"],
    cxx_std=17,
    extra_compile_args=["-O3", "-fno-math-errno", "-ffp-contract=fast", *omp, *extra],
    extra_link_args=omp,
)
setup(
    ext_modules=[] if portable else [ext], cmdclass={"build_ext": ZigBuild if zig else build_ext}
)
