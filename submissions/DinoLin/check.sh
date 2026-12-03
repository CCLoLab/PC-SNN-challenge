#!/usr/bin/env bash
# bash check.sh <check.npz> <check_out.npz> -- reads and writes the .txt forms.
set -euo pipefail
# Locate this folder with parameter expansion only (no $(dirname) fork).
if [[ $0 == */* ]]; then here=${0%/*}; else here=.; fi
exec "$here/pcsnn" check "${1%.npz}.txt" "${2%.npz}.txt"
