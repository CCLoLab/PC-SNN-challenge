#!/usr/bin/env bash
# Build the release binary in this folder's target/ (untimed). With
# PCSNN_DEVICE=gpu it includes the wgpu version (downloads crates once).
set -euo pipefail
cd "$(dirname "$0")"
if [ "${PCSNN_DEVICE:-cpu}" = gpu ]; then
    cargo build --release --quiet --features gpu
else
    cargo build --release --quiet
fi
