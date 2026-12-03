#!/usr/bin/env bash
# bash run.sh <inputs.npz> <result.npz>; reads the .npz, writes the .txt form.
set -euo pipefail
"$(dirname "$0")/target/release/pcsnn" run "$1" "${2%.npz}.txt"
