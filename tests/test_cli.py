from spiral_refine.cli import groups_for, main


def test_download_sets_and_dry_run(tmp_path, capsys):
    train = set(groups_for("fit", [2]))
    tests = {"lines", "fibres", "patches", "scores", "patch-metadata", "dev-patches"}
    assert not train & tests
    assert "checkpoint1" not in train
    assert "checkpoint2" in train
    assert (
        main(["fetch", "--for", "all", "--seeds", "1", "2", "--dry-run", "--data", str(tmp_path)])
        == 0
    )
    assert "bytes" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_mesh_report_keeps_json_clean_and_warns_about_contacts(capsys):
    import json

    from spiral_refine.cli import report_mesh

    report_mesh({"valid_quads": 604})
    result = capsys.readouterr()
    assert json.loads(result.out) == {"valid_quads": 604}
    assert "self-intersections" in result.err
    assert "docs/contacts.md" in result.err
