"""Verify the release inventory and record the origin of experiment runs."""

import argparse
from base64 import urlsafe_b64encode
import hashlib
import json
import os
import subprocess
from importlib import metadata

from .protocol import ASSET_ROOT, CHECKSUM_NAME, ROOT, read_json


def file_digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm)


def checkout_files(root):
    result = subprocess.check_output([
        "git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z",
    ])
    files = {os.fsdecode(name) for name in result.split(b"\0") if name}
    return sorted(name for name in files - {CHECKSUM_NAME} if (root / name).is_file())


def source_mismatches(root, expected):
    return sorted(name for name, digest in expected.items() if (
        not (root / name).is_file() or file_digest(root / name).hexdigest() != digest
    ))


def inventory_issues(root, expected):
    unlisted = set(checkout_files(root)).difference(expected)
    return [
        *(f"Missing or changed: {name}" for name in source_mismatches(root, expected)),
        *(f"Not listed: {name}" for name in sorted(unlisted)),
    ]


def installed_mismatches():
    issues = []
    for entry in metadata.files("contourmpq") or ():
        if entry.hash is None:
            continue
        path = entry.locate()
        if not path.is_file():
            issues.append(str(entry))
            continue
        encoded = urlsafe_b64encode(file_digest(path, entry.hash.mode).digest()).decode()
        if encoded.rstrip("=") != entry.hash.value:
            issues.append(str(entry))
    return issues


def source_state():
    bundle = read_json(ASSET_ROOT / CHECKSUM_NAME)
    if (ROOT / ".git").exists():
        commit = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain"], text=True
        ).splitlines()
    else:
        commit = None
        if ASSET_ROOT == ROOT:
            status = source_mismatches(ROOT, bundle["sha256"])
        else:
            status = installed_mismatches()
    return {
        "commit_sha": commit,
        "archived_source_commit": bundle["archived_source_commit"],
        "tree_clean": not status,
        "status_porcelain": status,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate the released source file inventory.")
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--check", action="store_true", help="Validate the release checksums.")
    options.add_argument("--refresh", action="store_true", help="Rebuild the manifest from Git.")
    args = parser.parse_args(argv)

    try:
        manifest = ASSET_ROOT / CHECKSUM_NAME
        bundle = read_json(manifest)
        in_git = (ROOT / ".git").exists()
        if args.refresh:
            if not in_git:
                raise ValueError("Refresh checksums from a Git checkout.")
            bundle["sha256"] = {
                name: file_digest(ROOT / name).hexdigest() for name in checkout_files(ROOT)
            }
            manifest.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        elif in_git:
            issues = inventory_issues(ROOT, bundle["sha256"])
            if issues:
                parser.exit(1, "\n".join(issues) + "\n")
        else:
            issues = source_state()["status_porcelain"]
            if issues:
                parser.exit(1, "\n".join(f"Missing or changed: {name}" for name in issues) + "\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    if ASSET_ROOT != ROOT:
        print("Verified the files of the installed ContourMPQ package.")
    else:
        action = "Recorded" if args.refresh else "Verified"
        print(f"{action} SHA-256 checksums for {len(bundle['sha256'])} release files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
