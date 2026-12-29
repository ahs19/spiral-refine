"""Versioned Vesuvius input catalogue and an integrity-checked local cache.

The compact manifest is a subset of PHerc0332/20251211183505/INVENTORY.json
(SHA-256 836604973d8e02e252e3b9fd8eee938e078e6831b9f80a2758903c1425bb96ba).
No annotation used for scoring is requested by the fit command.
"""

from __future__ import annotations

import gzip
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .fr20 import digest

ROOT = "https://dl.ash2txt.org/datasets/spiral_datasets/PHerc0332/20251211183505/"
FIT = ("axis", "tracks", "fields", "anchors")
SCORE = ("axis", "lines", "fibres", "patches", "scores")
_PATCH_ROOT = "graph_patches/v1/band_graph_4000/"
_thread = threading.local()


@dataclass(frozen=True)
class Entry:
    name: str
    group: str
    size: int
    sha256: str

    @property
    def url(self):
        return ROOT + self.name


@lru_cache(maxsize=1)
def entries() -> tuple[Entry, ...]:
    blob = files("spiral_refine").joinpath("inputs.json.gz").read_bytes()
    return tuple(Entry(k, *v) for k, v in json.loads(gzip.decompress(blob)).items())


def _session():
    if not hasattr(_thread, "session"):
        s = requests.Session()
        s.headers.update(
            {
                "User-Agent": "spiral-refine/0.1 public dataset downloader",
                "Accept-Encoding": "identity",
            }
        )
        retries = Retry(total=4, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504))
        s.mount("https://", HTTPAdapter(max_retries=retries))
        _thread.session = s
    return _thread.session


def _fetch(root: Path, entry: Entry) -> Path:
    dest = root / entry.name
    if dest.exists():
        if dest.stat().st_size != entry.size or digest(dest) != entry.sha256:
            raise ValueError(
                f"Existing input failed verification. Inspect it before replacing {dest}"
            )
        return dest
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_name(dest.name + ".partial")
    if tmp.is_symlink():
        raise ValueError(f"Refusing symbolic link at {tmp}")
    size = tmp.stat().st_size if tmp.exists() else 0
    if size > entry.size:
        raise ValueError(f"Unexpected partial file length at {tmp}")
    block = 16 << 20
    with tmp.open("ab") as out:
        while size < entry.size:
            end = min(entry.size, size + block)
            hdr = {} if size == 0 and end == entry.size else {"Range": f"bytes={size}-{end - 1}"}
            with _session().get(entry.url, stream=True, timeout=(15, 120), headers=hdr) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    expected = f"bytes {size}-{end - 1}/{entry.size}"
                    if r.headers.get("Content-Range") != expected:
                        raise OSError(f"Inconsistent byte range from {entry.url}")
                elif r.status_code == 200 and size == 0:
                    end = entry.size
                else:
                    raise OSError(f"Resume failed. Check the partial file for {entry.name}")
                for part in r.iter_content(1 << 20):
                    if size + len(part) > end:
                        raise OSError(f"Too many bytes from {entry.url}")
                    out.write(part)
                    size += len(part)
            if size != end:
                raise OSError(f"Incomplete transfer of {entry.name}. Retry to resume.")
    if digest(tmp) != entry.sha256:
        raise ValueError(f"Checksum mismatch. Inspect {tmp} before retrying.")
    os.replace(tmp, dest)
    return dest


class Dataset:
    def __init__(self, root):
        self.root = Path(root)

    def group(self, name):
        result = [self.root / e.name for e in entries() if e.group == name]
        if not result:
            raise KeyError(f"Unknown input group {name}")
        return result

    def file(self, group):
        (path,) = self.group(group)
        return path

    def patch_dir(self, name):
        return self.root / _PATCH_ROOT / name

    def checkpoint(self, seed):
        return self.file(f"checkpoint{seed}")

    def select(self, groups):
        groups = set(groups)
        unknown = groups - {e.group for e in entries()}
        if unknown:
            raise KeyError(f"Unknown input groups {sorted(unknown)}")
        return [e for e in entries() if e.group in groups]

    def fetch(self, groups, jobs=3, progress=print):
        items = self.select(groups)
        total = sum(e.size for e in items)
        progress(f"{len(items):,} inputs totalling {total:,} bytes if uncached.")
        if not 1 <= jobs <= 6:
            raise ValueError("Choose 1 to 6 concurrent transfers.")
        # Large downloads are range-resumable. Limit simultaneous open files.
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for i, path in enumerate(pool.map(lambda e: _fetch(self.root, e), items), start=1):
                if i <= 3 or i == len(items) or i % 100 == 0 or items[i - 1].size > 10**8:
                    progress(f"Verified {i}/{len(items)}  {path.name}")

    def verify(self, groups):
        for e in self.select(groups):
            path = self.root / e.name
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Use spiral-refine fetch first.")
            if path.stat().st_size != e.size or digest(path) != e.sha256:
                raise ValueError(f"Input failed verification: {path}")


class ReleaseEntry(Entry):
    @property
    def url(self):
        return "https://github.com/ahs19/spiral-refine/releases/download/v0.1.1/" + self.name


CORRECTIONS = {
    1: ReleaseEntry(
        "seed1.npz",
        "release",
        179970773,
        "61c3a93ac2040b3723aebd908a8acdb5f5746600b50447d17093b285f9b1538c",
    ),
    2: ReleaseEntry(
        "seed2.npz",
        "release",
        179827804,
        "4405bf9a155408e8e361b7adb01ef55094f2a999614056a122a1be68fcbd6b2f",
    ),
}


def fetch_correction(out, seed):
    """Download only the requested field and verify it before use."""
    return _fetch(Path(out), CORRECTIONS[seed])
