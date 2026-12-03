#!/usr/bin/env bash
# bash check.sh <check.npz> <check_out.npz>  (writes the plain-text form, check_out.txt)
set -euo pipefail
exec "$(dirname "$0")/pcsnn" check "$1" "${2%.npz}.txt"
