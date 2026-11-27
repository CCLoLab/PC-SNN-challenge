#!/usr/bin/env bash
# bash check.sh <check.npz> <check_out.npz>; reads and writes the .txt forms.
set -euo pipefail
here="$(dirname "$0")"
"$here/LuaJIT/src/luajit" "$here/main.lua" check "${1%.npz}.txt" "${2%.npz}.txt"
