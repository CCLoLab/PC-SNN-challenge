#!/usr/bin/env bash
# bash run.sh <inputs.npz> <result.npz>
set -euo pipefail
here="$(dirname "$0")"
uv run --offline --project "$here" python "$here/main.py" run "$1" "$2"
