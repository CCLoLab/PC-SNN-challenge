#!/usr/bin/env bash
# bash check.sh <check.npz> <check_out.npz>; reads the .npz, writes the .txt form.
set -euo pipefail
"$(dirname "$0")/target/release/pcsnn" check "$1" "${2%.npz}.txt"
