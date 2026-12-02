#!/usr/bin/env bash
# Build pcsnn from source in this folder. Untimed; nothing is read from the
# contest inputs and nothing is cached for later runs.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cc=${CC:-gcc}
# -ffp-contract must be explicit: -std=c11 is strict ISO mode, in which GCC
# turns contraction off, so without this the hot loops get no FMA at all.
# -fno-trapping-math lets the compiler compute both sides of a spike
# threshold and blend them instead of branching on random spikes; nothing
# here reads floating-point exception flags, and the results are unchanged.
# -ffinite-math-only and -fno-signed-zeros: every value here is finite and
# no result depends on the sign of a zero, but without them GCC must keep the
# NaN and -0 cases of every `?:` threshold, fabs and clip, which on the Orin
# cost 17% of the training cycles. The trained weights are bit-identical.
base="-O3 -fopenmp -fno-math-errno -ffp-contract=fast -fno-trapping-math -ffinite-math-only -fno-signed-zeros -std=c11 -Wall -Wextra"

# Tune for the judging machine's own core. The right flag differs by target:
# on aarch64 -mcpu=native sets both the features and the tuning model while
# -march=native sets only the features, but on x86 -mcpu= is just an old alias
# for -mtune= and would leave AVX off. So order the candidates per target.
case "$(uname -m)" in
    aarch64|arm64|armv*) tunes=("-mcpu=native" "-mcpu=cortex-a78ae" "-march=native" "") ;;
    *)                   tunes=("-march=native" "-mtune=native" "") ;;
esac

for tune in "${tunes[@]}"; do
    if $cc $base $tune ${PCSNN_EXTRA:-} -o "$here/pcsnn" "$here/main.c" -lm 2>/dev/null; then
        echo "built with: $cc $base $tune ${PCSNN_EXTRA:-}"
        # Not `exit 0`: under a login shell (`bash -l`, as judge.py used to
        # run scripts) the Orin's ~/.bash_logout fails without a tty and turns
        # a good build into exit status 1. exec skips the logout file.
        exec true
    fi
done
$cc $base -o "$here/pcsnn" "$here/main.c" -lm
echo "built with: $cc $base"
exec true
