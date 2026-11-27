#!/usr/bin/env bash
# bash check.sh <check.npz> <check_out.npz>
set -euo pipefail
here="$(dirname "$0")"
uv run --offline --project "$here" python "$here/main.py" check "$1" "$2"
