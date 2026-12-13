import hashlib
import json
import subprocess

import pytest

from contourmpq import provenance
from contourmpq.protocol import CHECKSUM_NAME, ROOT, read_json


def test_release_manifest_matches_repository():
    expected = read_json(ROOT / CHECKSUM_NAME)["sha256"]
    assert CHECKSUM_NAME not in expected
    assert provenance.source_mismatches(ROOT, expected) == []
    if (ROOT / ".git").exists():
        assert set(provenance.checkout_files(ROOT)) == expected.keys()


def test_git_inventory_tracks_additions_deletions_and_content(tmp_path, monkeypatch, capsys):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    monkeypatch.setattr(provenance, "ROOT", tmp_path)
    monkeypatch.setattr(provenance, "ASSET_ROOT", tmp_path)
    manifest = tmp_path / CHECKSUM_NAME
    manifest.write_text(json.dumps({"archived_source_commit": "original", "sha256": {}}))
    (tmp_path / ".gitignore").write_text("ignored.txt\n")
    (tmp_path / "ignored.txt").write_text("not in the release\n")
    modified = tmp_path / "README.md"
    deleted = tmp_path / "old.txt"
    modified.write_bytes(b"original\n")
    deleted.touch()

    assert provenance.main(["--refresh"]) == 0
    bundle = read_json(manifest)
    assert bundle["archived_source_commit"] == "original"
    assert set(bundle["sha256"]) == {".gitignore", "README.md", "old.txt"}
    assert bundle["sha256"]["README.md"] == hashlib.sha256(b"original\n").hexdigest()
    assert provenance.main(["--check"]) == 0

    modified.write_text("changed\n")
    deleted.unlink()
    (tmp_path / "new.txt").touch()
    with pytest.raises(SystemExit) as error:
        provenance.main(["--check"])
    assert error.value.code == 1
    assert capsys.readouterr().err.splitlines() == [
        "Missing or changed: README.md", "Missing or changed: old.txt", "Not listed: new.txt",
    ]
    assert provenance.main(["--refresh"]) == 0
    assert provenance.main(["--check"]) == 0


def test_extracted_source_checks_released_files_without_git(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "ROOT", tmp_path)
    monkeypatch.setattr(provenance, "ASSET_ROOT", tmp_path)
    path = tmp_path / "README.md"
    path.write_bytes(b"release\n")
    (tmp_path / CHECKSUM_NAME).write_text(json.dumps({
        "archived_source_commit": "original",
        "sha256": {path.name: hashlib.sha256(b"release\n").hexdigest()},
    }))
    assert provenance.source_state() == {
        "commit_sha": None, "archived_source_commit": "original",
        "tree_clean": True, "status_porcelain": [],
    }
    path.write_bytes(b"edited\n")
    assert provenance.source_state()["status_porcelain"] == [path.name]
    assert not provenance.source_state()["tree_clean"]
