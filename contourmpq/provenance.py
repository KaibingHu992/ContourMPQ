"""Provenance for a Git checkout or the immutable source bundle."""

import hashlib
import subprocess
from pathlib import Path

from .protocol import ROOT, read_json


def source_state():
    bundle = read_json(ROOT / "source-checksums.json")
    if (ROOT / ".git").exists():
        commit = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain"], text=True
        ).splitlines()
    else:
        commit = None
        status = []
        for name, expected in bundle["sha256"].items():
            path = ROOT / Path(name)
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                status.append(name)
    return {
        "commit_sha": commit,
        "archived_source_commit": bundle["archived_source_commit"],
        "tree_clean": not status,
        "status_porcelain": status,
    }
