#!/usr/bin/env bash
# Build the C implementation from source in this folder (untimed).
# build.conf, if present, may set CC and EXTRA (extra compiler flags); it is
# written by tune_orin.py after measuring the variants on the target.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
CC=gcc
EXTRA=""
if [ -f "$here/build.conf" ]; then . "$here/build.conf"; fi
command -v "$CC" >/dev/null 2>&1 || CC=gcc
case "$(uname -m)" in
    aarch64 | arm64) arch="-mcpu=native" ;;   # Jetson Orin: Cortex-A78AE, NEON
    *) arch="-march=native" ;;
esac
# All values stay finite and no result depends on the sign of a zero, so these
# two flags only let the compiler drop NaN / -0 bookkeeping (same output bits).
flags="-O3 -std=gnu11 -pthread -ffinite-math-only -fno-signed-zeros $EXTRA"
if ! "$CC" $flags $arch -o "$here/pcsnn" "$here/main.c" -lm; then
    echo "build.sh: $CC $arch failed, building with gcc -O3 only" >&2
    gcc -O3 -std=gnu11 -pthread -o "$here/pcsnn" "$here/main.c" -lm
fi
