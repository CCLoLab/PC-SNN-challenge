#!/usr/bin/env bash
# Compile main.c inside this folder (untimed). CC may name another C compiler.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
case "$(uname -m)" in
  aarch64|arm64) arch="-mcpu=native" ;;
  *) arch="-march=native" ;;
esac
${CC:-gcc} -O3 $arch -pthread -o "$here/pcsnn" "$here/main.c" -lm
