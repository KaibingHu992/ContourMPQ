#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"

output="$(mktemp -d "${TMPDIR:-/tmp}/contourmpq-verification.XXXXXXXX")"
trap 'rm -rf -- "$output"' EXIT

python3 -m contourmpq.provenance --check
python3 -m ruff check
python3 -m pytest -q -ra
bash scripts/reproduce/paper.sh --tex-only --output "$output/paper"
