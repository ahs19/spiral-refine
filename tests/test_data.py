import hashlib

import pytest

from spiral_refine.data import FIT, Dataset, Entry, _fetch, entries
from spiral_refine.fr20 import AXIS_SHA256, CHECKPOINTS


def test_catalogue_membership(tmp_path):
    d = Dataset(tmp_path)
    assert len(d.group("lines")) == 51
    assert len(d.group("patches")) == 597 * 3 + 1
    assert len(d.group("dev-patches")) == 104 * 3
    assert not set(d.group("patches")) & set(d.group("dev-patches"))
    assert len(d.select(FIT)) == 8
    for i, sha in CHECKPOINTS.items():
        assert d.select([f"checkpoint{i}"])[0].sha256 == sha
    assert d.select(["axis"])[0].sha256 == AXIS_SHA256
    assert len({e.name for e in entries()}) == len(entries())
    for e in entries():
        assert not e.name.startswith("/") and ".." not in e.name.split("/")
        assert len(e.sha256) == 64 and e.size > 0


def test_offline_checksum_refuses_an_altered_input(tmp_path):
    body = b"verified file"
    fn = tmp_path / "entry"
    fn.write_bytes(body)
    info = Entry("entry", "group", len(body), hashlib.sha256(body).hexdigest())
    assert _fetch(tmp_path, info) == fn
    fn.write_bytes(b"X" * len(body))
    with pytest.raises(ValueError, match="verification"):
        _fetch(tmp_path, info)
    assert fn.read_bytes() == b"X" * len(body)


def test_restore_named_asset(tmp_path, monkeypatch):
    from spiral_refine.data import CORRECTIONS, ReleaseEntry, fetch_correction

    buf = b"seed one"
    item = ReleaseEntry("seed1.npz", "release", len(buf), hashlib.sha256(buf).hexdigest())
    assert item.url.endswith("/v0.1.1/seed1.npz")
    monkeypatch.setitem(CORRECTIONS, 1, item)
    p = tmp_path / item.name
    p.write_bytes(buf)
    assert fetch_correction(tmp_path, 1) == p
    p.write_bytes(b"x" * len(buf))
    with pytest.raises(ValueError):
        fetch_correction(tmp_path, 1)


def test_changed_ct_block_with_same_length(tmp_path):
    from spiral_refine.ct import CT

    p = tmp_path / "1" / "2" / "3"
    p.parent.mkdir(parents=True)
    p.write_bytes(bytes(128**3))
    p.with_suffix(".sha256").write_text("0" * 64)
    with pytest.raises(ValueError, match="digest mismatch"):
        CT(tmp_path, offline=True)._chunk((1, 2, 3))
