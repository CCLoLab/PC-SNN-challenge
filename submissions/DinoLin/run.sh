#!/usr/bin/env bash
# bash run.sh <inputs.npz> <result.npz> -- reads and writes the .txt forms.
set -euo pipefail
# Locate this folder with parameter expansion only (no $(dirname) fork).
if [[ $0 == */* ]]; then here=${0%/*}; else here=.; fi
exec "$here/pcsnn" run "${1%.npz}.txt" "${2%.npz}.txt"
