#!/usr/bin/env bash
# bash check.sh <check.npz> <check_out.npz>
set -euo pipefail
d=${0%/*}; [ "$d" = "$0" ] && d=.
exec "$d/pcsnn" check "$1" "$2"
