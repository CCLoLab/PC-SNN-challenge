#!/usr/bin/env bash
# Install NumPy into this folder's own .venv (untimed; network allowed).
set -euo pipefail
uv sync --project "$(dirname "$0")"
