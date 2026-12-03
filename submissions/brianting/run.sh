#!/usr/bin/env bash
# bash run.sh <inputs.npz> <result.npz>  (writes the plain-text form, result.txt)
set -euo pipefail
exec "$(dirname "$0")/pcsnn" run "$1" "${2%.npz}.txt"
