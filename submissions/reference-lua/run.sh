#!/usr/bin/env bash
# bash run.sh <inputs.npz> <result.npz>; reads and writes the .txt forms.
set -euo pipefail
here="$(dirname "$0")"
"$here/LuaJIT/src/luajit" "$here/main.lua" run "${1%.npz}.txt" "${2%.npz}.txt"
