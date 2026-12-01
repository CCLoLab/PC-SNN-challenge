#!/usr/bin/env bash
# bash run.sh <inputs.npz> <result.npz>  (reads and writes the plain-text forms)
set -euo pipefail
exec "$(dirname "$0")/pcsnn" run "${1%.npz}.txt" "${2%.npz}.txt"
