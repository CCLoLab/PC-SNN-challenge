#!/usr/bin/env bash
# bash check.sh <check.npz> <check_out.npz>  (reads and writes the plain-text forms)
set -euo pipefail
exec "$(dirname "$0")/pcsnn" check "${1%.npz}.txt" "${2%.npz}.txt"
