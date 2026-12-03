#!/usr/bin/env bash
# Compile main.c with the system gcc (untimed). No packages to install.
set -euo pipefail
cd "$(dirname "$0")"
case "$(uname -m)" in
  aarch64|arm64) arch="-mcpu=native" ;;   # the Orin: Cortex-A78AE, NEON
  *) arch="-march=native" ;;
esac
# All values stay finite and no result depends on the sign of zero, so the two
# -f flags only drop NaN and -0 bookkeeping.
"${CC:-gcc}" -std=c11 -O3 -ffinite-math-only -fno-signed-zeros $arch -pthread -o pcsnn main.c -lm
