"""Small open checks of the contact mask and the two published archives."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts" / "contacts"))
    return importlib.import_module("screen")


def overlapping():
    rows, cols = np.mgrid[:4, :5]
    xyz = np.stack((cols % 3, rows, np.full_like(rows, 5)), axis=-1).astype(np.int32)
    xyz[:, 2] = -1
    # The two disconnected strips coincide. Include one exact pair to
    # test conservative expansion of this particular mask.
    return xyz, {
        "quads": 6,
        "triangles": 24,
        "zero_area": 0,
        "triangle_id_pairs": [[0, 12]],
        "confirmed_pairs": 1,
        "nonincident_contacts": 1,
        "beyond_incidence": 0,
        "quad_indices": [[0, 0], [0, 3]],
    }


def test_remove_both_cells_and_neighbours(screen):
    xyz, rep = overlapping()
    backup = xyz.copy()
    keep, change = screen.make_mask(xyz, rep)
    np.testing.assert_array_equal(xyz, backup)
    assert not keep[:2].any()
    np.testing.assert_array_equal(keep[2:], backup[2:, :, 0] >= 0)
    assert change["vertices_masked"] == 8
    assert change["retained_quads"] == 2
    assert change["quads_removed"] == 4
    assert change["affected_quads"] == 2


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("zero_area", 1, "grid differ"),
        ("triangles", 12, "grid differ"),
        ("triangle_id_pairs", [[0, 2]], "Incompatible"),
        ("triangle_id_pairs", [[0, 8]], "outside"),
        ("triangle_id_pairs", [[0, 12], [0, 12]], "Pair count"),
        ("nonincident_contacts", 0, "totals differ"),
        ("quad_indices", [[0, 0]], "Index and pairs"),
    ],
)
def test_corrupt_evidence_rejected(screen, field, value, expected):
    xyz, rep = overlapping()
    rep[field] = value
    with pytest.raises(ValueError, match=expected):
        screen.make_mask(xyz, rep)


def test_no_mask_without_exact_confirmation(screen):
    xyz, rep = overlapping()
    xyz[:, 3:, 2] += 1
    with pytest.raises(ValueError, match="Unconfirmed defect"):
        screen.make_mask(xyz, rep)
    rep.update(confirmed_pairs=0, nonincident_contacts=0, triangle_id_pairs=[], quad_indices=[])
    keep, change = screen.make_mask(xyz, rep)
    np.testing.assert_array_equal(keep, xyz[..., 0] >= 0)
    assert change["quads_removed"] == 0


def test_touching_shared_corner_and_overlap(screen):
    a = [(0, 0), (0, 1), (1, 0)]
    b = [(0, 0), (0, 2), (1, 2)]
    xyz = np.array([[[4, 4, 1], [8, 4, 1], [0, 4, 1]], [[4, 8, 1], [0, 0, 1], [4, 0, 1]]])
    assert not screen.independent(a, b, xyz)
    xyz[0, 2] = [6, 6, 1]
    assert screen.independent(a, b, xyz)


def test_coplanar_shared_edge(screen):
    a = [(0, 0), (0, 1), (1, 0)]
    b = [(0, 0), (0, 1), (1, 1)]
    xyz = np.array([[[1, 4, 1], [6, 4, 1]], [[4, 8, 1], [4, 2, 1]]])
    assert not screen.independent(a, b, xyz)
    xyz[1, 1, 1] = 6
    assert screen.independent(a, b, xyz)
    xyz[1, 1, 2] = 2
    assert not screen.independent(a, b, xyz)


def test_exact_conversion_rejects_partial_missing_or_rounding(screen):
    import io

    import tifffile

    class Raster:
        def __init__(self, x):
            self.x = x

        def read(self, name):
            b = io.BytesIO()
            z = np.array([[self.x if name.endswith("/x.tif") else 6, -1], [1, 2]], dtype="f4")
            tifffile.imwrite(b, z)
            return b.getvalue()

    for v in [-1.0, np.nan, 1 / 8192, 2**18]:
        with pytest.raises(ValueError):
            screen.block(Raster(v), "grid")
    xyz = screen.block(Raster(1 / 4096), "grid")
    assert xyz[0, 0, 0] == 1
    assert np.all(xyz[0, 1] == -1)


def test_packaging_requires_contact_mask(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from pack_assets import sources

    atlas = tmp_path / "atlas"
    atlas.mkdir()
    for contact_mask in [None, {"retained_quads": 1, "quads_removed": 0, "input_quads": 1}]:
        (atlas / "index.json").write_text(
            json.dumps({"tiles": [], "valid_quads": 2, "contact_mask": contact_mask})
        )
        with pytest.raises(ValueError, match="contact screen"):
            list(sources(tmp_path, "atlas"))


def test_replay_evidence_and_coverage(screen):
    raw = screen.REPLAY.read_bytes().replace(b"\r\n", b"\n")
    assert (
        hashlib.sha256(raw).hexdigest()
        == "5c0228acf2226a18f7628d028211566de44c2668b92ea213b009f1ff045b0321"
    )
    report = json.loads(raw)
    info = json.loads((ROOT / "results/atlas/index.json").read_bytes())
    screen.check_index(info)
    assert report["archive_sha256"] == screen.SHA["atlas"]
    mask = info["contact_mask"]
    assert mask["affected_quads"] == len(report["quad_indices"]) == 139
    assert mask["triangle_pair_defects"] == len(report["triangle_id_pairs"]) == 425
    assert mask["input_quads"] - mask["quads_removed"] == info["valid_quads"] == 20594713
    assert sum(t["contact_quads_removed"] for t in info["tiles"]) == 600
    assert sum(t["valid_quads"] for t in info["tiles"]) == mask["retained_quads"]


def test_subdivision_witness_and_separation(screen):
    from subdivide import LEVELS, assess, first_hit, triangles

    line = np.arange(17, dtype=np.float32)
    r, c = np.meshgrid(line, line, indexing="ij")
    flat = np.stack([r, c, np.full_like(c, 9)], axis=-1)
    crossing = np.stack([np.full_like(c, 8), c, r], axis=-1)
    no_hit = flat.copy()
    no_hit[..., 2] += 1 / (4 * screen.SCALE)
    assert first_hit(triangles(flat), triangles(no_hit)) is None
    z = assess({0: flat, 1: crossing}, [(0, 1)])
    assert [z[str(n)]["pairs"] for n in LEVELS] == [1] * len(LEVELS)
    for n in LEVELS:
        k, u, v = z[str(n)]["witnesses"][0]
        assert k == 0 and 0 <= u < 4 * n * n and 0 <= v < 4 * n * n
    with pytest.raises(ValueError, match="Zero-area"):
        triangles(np.zeros((2, 2, 3)))


def test_subdivision_counts_one_pair_once(screen):
    from subdivide import selected

    n, pairs = selected(json.loads(screen.REPLAY.read_bytes()))
    assert (n, len(pairs), len(set().union(*pairs))) == (306, 66, 77)


def test_support_restriction_excludes_either_missing_cell(screen):
    from control import WIDTH, compare_sets, select

    cells = np.ones((2, WIDTH - 1), dtype=bool)
    report = {"triangle_id_pairs": [[0, 8], [1, 9], [8, 13], [0, 4 * WIDTH + 2]]}
    cells[0, 2] = False
    p, c = select(report, cells)
    assert p == {(0, 4 * WIDTH + 2)}
    assert c == {0, WIDTH}
    assert compare_sets(c, {WIDTH, 3, 4}) == {
        "reference": 2,
        "refined": 3,
        "both": 1,
        "only_reference": 1,
        "only_refined": 2,
    }


def test_cross_section_segment_length_and_orientation(screen):
    from section import intersection

    a = np.array([[1, 1, 3], [5, 1, 3], [1, 5, 3]], dtype=float)
    b = np.array([[2, 0, 1], [2, 0, 5], [2, 6, 3]], dtype=float)
    length, centre, axis, basis = intersection(a, b)
    assert length == pytest.approx(3)
    np.testing.assert_allclose(centre, [2, 2.5, 3])
    np.testing.assert_allclose(axis @ basis, [0, 0], atol=1e-12)
    np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-12)
    assert intersection(a, a + [0, 0, 2]) is None


def test_missing_contact_mask_rejected_on_new_grid(screen, tmp_path):
    p = tmp_path / "input.zip"
    p.write_bytes(b"other grid")
    with pytest.raises(ValueError, match="v0.1.0"):
        screen.read_archive(p)


def test_packaged_counts_separate_from_input_mask(screen):
    report = json.loads((ROOT / "results/contacts/final-contacts.json").read_bytes())
    info = json.loads((ROOT / "results/atlas/index.json").read_bytes())
    assert report["contact_mask"] == info["contact_mask"]
    assert report["affected_quads"] == len(report["quad_indices"]) == 0
    assert report["confirmed_pairs"] == len(report["triangle_id_pairs"]) == 0
    assert report["quads"] == report["contact_mask"]["retained_quads"]
    assert report["contact_mask"]["affected_quads"] == 139
    assert report["nonincident_contacts"] == report["beyond_incidence"] == report["zero_area"] == 0
    assert report["triangles"] == 4 * report["quads"]
    assert (
        report["overlapping_boxes"]
        == report["tested_pairs"] + report["incident_pairs"] + report["incompatible_pairs"]
    )
    assert report["matched_seams"] == 18 and report["retained_coordinates_unchanged"]


@pytest.mark.parametrize("level", [0, 2])
def test_screened_window_preserves_units_and_holes(screen, tmp_path, level):
    import tifffile
    from mesh import load_mesh, save_filtered

    from spiral_refine.surface import write_surface

    y, x = np.mgrid[2:6, 4:10]
    xyz = np.stack([x, y, np.full_like(x, 20)], axis=-1).astype(np.float32)
    source = tmp_path / "source"
    write_surface(source, xyz, 1, "Refined PHerc0332", level=level, orientation={"top": True})
    valid = np.ones(x.shape, dtype=np.uint8)
    valid[0, 0] = 0
    tifffile.imwrite(source / "mask.tif", valid)
    meta, grid = load_mesh(source, level)
    assert np.all(grid[0, 0] == -1)
    assert np.array_equal(grid[1:], xyz[1:] * 4 * screen.SCALE)
    keep = grid[..., 0] >= 0
    keep[3, 2] = False
    dest = tmp_path / "new"
    saved = save_filtered(dest, level, meta, grid, keep)
    assert np.array_equal(saved[keep], grid[keep])
    assert np.all(saved[~keep] == -1)
    other = json.loads((dest / "meta.json").read_bytes())
    assert other["grid_orientation"] == meta["grid_orientation"]
    assert other["scale"] == meta["scale"]
    assert other["uuid"] != meta["uuid"]
    with pytest.raises(ValueError, match="level mismatch"):
        load_mesh(dest, 2 - level)
    with pytest.raises(ValueError, match="No cells remain"):
        save_filtered(tmp_path / "empty", level, meta, grid, np.zeros_like(keep))


def test_no_cross_window_cells_and_exact_section(screen):
    from overlay import segments
    from windows import join

    from spiral_refine.surface import supported_quads

    y, x = np.mgrid[0:4, 0:5]
    a = np.stack([x, y, np.ones_like(x)], axis=-1) * 4 * screen.SCALE
    b = a.copy()
    b[..., 2] += 4 * screen.SCALE
    merged = join([a, b])
    assert int(supported_quads(merged[..., 0] >= 0).sum()) == 24
    assert np.all(merged[:, 5] == -1)
    cut_info = {
        "centre_xyz_L2": [0, 1.5, 0],
        "plane_normal_xyz": [0, 1, 0],
        "in_plane_axes_xyz": [[1, 0, 0], [0, 0, 1]],
    }
    lines = segments(merged, cut_info)
    assert len(lines) == 16
    assert all(segment[0, 1] == segment[1, 1] for segment in lines)


def test_published_resolution_counts(screen):
    doc = json.loads((ROOT / "results/contacts/subdivision.json").read_bytes())
    assert doc["pairs"] == len(doc["cell_pairs"]) == 66
    for label, values in (("reference", [4, 0, 0, 0, 0]), ("refined", [66, 1, 0, 0, 0])):
        for n, value in zip([1, 2, 4, 8, 16], values, strict=True):
            data = doc[label][str(n)]
            assert data["pairs"] == len({v[0] for v in data["witnesses"]}) == value
            for m, i, j in data["witnesses"]:
                assert 0 <= m < 66 and 0 <= i < 4 * n * n and 0 <= j < 4 * n * n


def test_reference_common_support_and_transfer(screen):
    def result(name):
        return json.loads((ROOT / "results" / "contacts" / (name + ".json")).read_bytes())

    control = result("control")
    reference = result("control.reference")
    assert control["reference_quads"] == reference["quads"]
    assert reference["confirmed_pairs"] == 27 and reference["affected_quads"] == 9
    assert control["common_quads"] + control["reference_only_quads"] == control["reference_quads"]
    assert control["common_quads"] + control["refined_only_quads"] == control["refined_quads"]
    assert control["common_support_pairs"]["reference"] == 0
    assert control["common_support_pairs"]["refined"] == 344
    assert control["common_support_implicated_cells"]["refined"] == 120
    assert control["readback"]["points"] == 94039
    assert control["readback"]["max_abs_L2"] < 0.01


def test_transfer_keeps_original_cells_and_units(screen):
    from transfer import move, stats

    class Shift:
        def apply(self, points, *, inverse):
            assert inverse
            return points + np.array([1, 2, 3], dtype="f4")

    grid, _ = overlapping()
    valid = grid[..., 0] >= 0
    grid[valid] += 20 * 4 * screen.SCALE
    before = grid.copy()
    moved, digest = move(grid, Shift())
    assert np.array_equal(grid, before)
    assert np.all(moved[~valid] == -1)
    assert np.all(moved[valid] - before[valid] == np.array([1, 2, 3]) * 4 * screen.SCALE)
    assert digest == hashlib.sha256(moved.astype("<i4").tobytes()).hexdigest()
    assert stats(moved, before, valid) == {
        "vertices": int(valid.sum()),
        "exact": 0,
        "mean_max_axis_L2": 3,
        "max_abs_L2": 3,
    }


def test_local_evidence_and_mesh_hashes(screen):
    from mesh import hashes, load_mesh

    from spiral_refine.surface import supported_quads

    example = ROOT / "examples/crossing"
    info = json.loads((example / "windows.json").read_bytes())
    sec = json.loads((ROOT / "results/contacts/section.json").read_bytes())
    ct = json.loads((example / "oblique.json").read_bytes())
    assert hashlib.sha256((example / "oblique.png").read_bytes()).hexdigest() == ct["sha256"]
    assert ct["origin_xyz"] == sec["centre_xyz_L2"]
    assert ct["basis_xyz"] == sec["in_plane_axes_xyz"]
    assert len(ct["chunks"]) == 3
    for name, n in [("reference", 70121), ("refined", 77964)]:
        arm = info[name]
        assert arm["after_contact_screen"]["quads"] == n
        assert arm["after_contact_screen"]["confirmed_pairs"] == 0
        assert arm["before_contact_screen"]["confirmed_pairs"] == 0
        for record, t in zip(arm["windows"], sec["traces"], strict=True):
            path = example / record["name"]
            assert hashes(path) == record["sha256"]
            assert record["cell"] == t["cell"]
            _, grid = load_mesh(path, 0)
            assert grid.shape == (201, 201, 3)
            assert supported_quads(grid[..., 0] >= 0).sum() == record["valid_quads"]


def test_recorded_transfer_compares_original_support(screen):
    folder = ROOT / "results/contacts"
    reference = json.loads((folder / "control.reference.json").read_bytes())
    control = json.loads((folder / "control.json").read_bytes())
    transfer = json.loads((folder / "transfer.json").read_bytes())
    assert reference["source"] == transfer["input_grid"] == control["source"]
    assert transfer["correction_sha256"] == control["correction_sha256"]
    assert transfer["input_archive"] == screen.SHA["atlas"]
    assert transfer["matched_to_archived"]["vertices"] == control["common_vertices"]
    assert transfer["common_quads"] == control["common_quads"]
    assert transfer["reference_quads"] == control["reference_quads"] == transfer["moved"]["quads"]
    before = {tuple(t) for t in reference["triangle_id_pairs"]}
    after = {tuple(t) for t in transfer["moved"]["triangle_id_pairs"]}
    changes = transfer["full_input_vs_moved"]["triangle_pairs"]
    assert len(before) == changes["reference"]
    assert len(after) == changes["refined"]
    assert len(before & after) == changes["both"]
    assert len(before - after) == changes["only_reference"]
    assert len(after - before) == changes["only_refined"]
    common = transfer["common_input_vs_moved"]["triangle_pairs"]
    same = transfer["common_archive_vs_moved"]
    assert same["pairs_in_both"] + same["only_archived"] == 344
    assert same["pairs_in_both"] + same["only_moved"] == common["refined"]
    assert common["reference"] == 0 and common["refined"] <= changes["refined"]


@pytest.mark.parametrize("level", [0, 2])
def test_screen_preserves_small_float32_coordinates(screen, tmp_path, level):
    from mesh import load_mesh, save_filtered

    from spiral_refine.surface import read_xyz, write_surface

    yy, xx = np.mgrid[:4, :5]
    xyz = np.stack([400 + xx, 700 + yy, 3000 + xx], axis=2).astype(np.float32)
    xyz[0, 0, 0] = np.nextafter(np.float32(1600), np.float32(np.inf)) / 4
    source = tmp_path / "source"
    write_surface(source, xyz, 1, "PHerc0332", level=level)
    meta, grid = load_mesh(source, level)
    assert meta["_units_per_L0"] == [8192, 4096, 4096]
    assert grid[0, 0, 0] == 1600 * 8192 + 1
    meta["scale"][1] *= 1 + 2e-7
    for first in [True, False]:
        keep = np.ones_like(xx, dtype=bool)
        keep[0, 0] = first
        dest = tmp_path / str(first)
        out = save_filtered(dest, level, meta, grid, keep)
        assert np.array_equal(grid[keep], out[keep])
        assert np.array_equal(read_xyz(source)[keep], read_xyz(dest)[keep])
        assert "_units_per_L0" not in json.loads((dest / "meta.json").read_bytes())
    meta["scale"][1] *= 1.1
    with pytest.raises(ValueError, match="equal positive scale"):
        save_filtered(tmp_path / "bad", level, meta, grid, keep)


def test_checker_never_rounds_to_fit_30_bits(screen):
    from mesh import exact_grid, span

    data = np.ones((2, 2, 3), np.float64)
    missing = np.zeros((2, 2), bool)
    data[0, 0, 0] = np.nextafter(np.float32(1), np.float32(2))
    data[-1, -1, 0] = 128
    with pytest.raises(ValueError, match="30-bit"):
        exact_grid(data, missing)
    with pytest.raises(ValueError, match="finer precision"):
        exact_grid(data, missing, [4096] * 3)
    data[-1, -1, 0] = 127
    g, units = exact_grid(data, missing)
    assert units == [2**23, 4096, 4096]
    assert g[0, 0, 0] == 2**23 + 1
    assert 0 < span(g, 2**40, 256) < 2**30


def test_pinned_replay_accepts_only_lf_or_crlf(screen, tmp_path):
    body = screen.REPLAY.read_bytes().replace(b"\r\n", b"\n")
    path = tmp_path / "windows.json"
    path.write_bytes(body.replace(b"\n", b"\r\n"))
    assert screen.read_report(path) == json.loads(body)
    for bad in (body + b" ", body.replace(b"\n", b"\\r\\n"), body.replace(b"\n", b"\r")):
        path.write_bytes(bad)
        with pytest.raises(ValueError, match="Published report changed"):
            screen.read_report(path)


def test_strip_versions_and_rejected_zip(screen, monkeypatch, tmp_path):
    import run

    p = tmp_path / "PHerc0332-strip.zip"
    for tag, digest in [("v0.1.0", run.SHA["strip"]), ("v0.1.1", run.STRIP_011)]:
        monkeypatch.setattr(run, "sha256", lambda _, value=digest: value)
        checksum, url = run.verified_archive(p, "strip")
        assert checksum == digest and f"/{tag}/" in url
        with pytest.raises(ValueError, match="unscreened atlas"):
            run.verified_archive(p, "atlas")
    monkeypatch.setattr(run, "sha256", lambda _: "0" * 64)
    with pytest.raises(ValueError, match="strip"):
        run.verified_archive(p, "strip")


def test_local_pairs_pack_without_artificial_contacts(screen):
    from local_resolution import WIDTH, layout, pack, selected, verify_archived

    a, b = WIDTH + 2, WIDTH + 4
    report = {"triangle_id_pairs": [[4 * a, 4 * (a + 1)], [4 * a, 4 * b]]}
    assert list(selected(report)) == [(a, a + 1)]
    assert layout(a, b) == (1, 2, 1, 3)
    rows, cols = np.mgrid[0:2, 0:3]
    x = np.stack([cols + 30, rows + 1, rows + 3], axis=-1).astype(np.int32)
    p, q = x[:, :2], x[:, 1:]
    assert verify_archived({(a, a + 1): []}, {a: p, a + 1: q})["triangle_pairs"] == 0
    with pytest.raises(ValueError, match="disagreement"):
        verify_archived({(a, a + 1): [(4 * a, 4 * (a + 1))]}, {a: p, a + 1: q})
    grid, height = pack([p, q])
    assert grid[:2, :, 0].max() < grid[height : height + 2, :, 0].min()
    assert np.all(grid[height - 1] == -1)
    assert np.array_equal(np.diff(grid[:2], axis=1), np.diff(p, axis=1))
