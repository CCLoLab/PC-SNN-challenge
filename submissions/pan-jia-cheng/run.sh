#!/usr/bin/env bash
# bash run.sh <inputs.npz> <result.npz>
set -euo pipefail
exec "$(dirname "$0")/pcsnn" run "$1" "$2"
