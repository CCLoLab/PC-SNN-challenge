#!/usr/bin/env bash
# bash check.sh <check.npz> <check_out.npz>
set -euo pipefail
exec "$(dirname "$0")/pcsnn" check "$1" "$2"
