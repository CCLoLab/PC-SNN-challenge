#!/usr/bin/env bash
# Build ./pcsnn from pcsnn.c inside this folder (untimed). It reads nothing
# from the contest inputs, writes nothing outside this folder, needs no
# network, and reads no environment variables: the compiler and every flag
# are fixed here, so the same flags are used on x86-64 and on aarch64.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cc=gcc

# Every value in the program is finite, no result depends on the sign of a
# zero, and no floating-point exception flag is read, so these three flags
# let GCC drop NaN / -0 / trap bookkeeping without changing any result.
# -ffp-contract=off: never fuse a*b+c into an FMA (aarch64 always has FMA,
# baseline x86-64 does not, so fusing would make the two give different
# numbers). No -ffast-math / -fassociative-math: summation order is fixed.
flags="-O3 -std=gnu11 -pthread -Wall -Wextra -fno-math-errno -ffinite-math-only -fno-signed-zeros -fno-trapping-math -ffp-contract=off"
# Keeps the target's tuning out of contraction decisions; dropped if this
# gcc does not know the parameter.
params=("--param=avoid-fma-max-bits=0" "")
# Tune for the host core, with fallbacks. On aarch64 -mcpu= sets both the ISA
# features and the tuning (the judging Orin is a Cortex-A78AE); on x86
# -march=native does the same job. The last fallback is no tuning flag.
case "$(uname -m)" in
    aarch64|arm64|armv*) tunes=("-mcpu=native" "-mcpu=cortex-a78ae" "") ;;
    *)                   tunes=("-march=native" "") ;;
esac

for param in "${params[@]}"; do
    for tune in "${tunes[@]}"; do
        if $cc $flags $param $tune -o "$here/pcsnn" "$here/pcsnn.c" -lm 2>"$here/build.err"; then
            if [ -s "$here/build.err" ]; then echo "warnings:" >&2; cat "$here/build.err" >&2; fi
            rm -f "$here/build.err"
            echo "built: $cc $flags $param $tune"
            # Show what a "native" tune resolved to (information only).
            case "$tune" in
                -mcpu=native)  $cc -mcpu=native -Q --help=target 2>/dev/null | grep -E '^ +-mcpu=' || true ;;
                -march=native) $cc -march=native -Q --help=target 2>/dev/null | grep -E '^ +-march=' || true ;;
            esac
            # `exec true`, not `exit 0`: if this ever runs as a login shell, a
            # failing ~/.bash_logout (seen on a Jetson without a tty) would
            # turn a good build into exit status 1; exec skips it.
            exec true
        fi
    done
done
echo "build.sh: every compiler invocation failed; last errors:" >&2
cat "$here/build.err" >&2
exit 1
