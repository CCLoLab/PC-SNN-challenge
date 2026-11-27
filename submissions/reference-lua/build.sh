#!/usr/bin/env bash
# Build LuaJIT from source into this folder (untimed; network allowed).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
commit=3bfb8fa4ab970b36d42d108ead04e92341c49998  # LuaJIT v2.1 branch as of 2026-11-27
if [ ! -x "$here/LuaJIT/src/luajit" ] && [ ! -x "$here/LuaJIT/src/luajit.exe" ]; then
    rm -rf "$here/LuaJIT"
    git init -q "$here/LuaJIT"
    git -C "$here/LuaJIT" fetch -q --depth 1 https://github.com/LuaJIT/LuaJIT.git "$commit"
    git -C "$here/LuaJIT" checkout -q FETCH_HEAD
    make -C "$here/LuaJIT" -j"$(nproc 2>/dev/null || echo 4)"
fi
