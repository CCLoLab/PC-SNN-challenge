#!/usr/bin/env bash
# bash run.sh <inputs.npz> <result.npz>
# The folder is found with bash string operations: $(dirname ...) would fork.
set -euo pipefail
d=${0%/*}; [ "$d" = "$0" ] && d=.
exec "$d/pcsnn" run "$1" "$2"
