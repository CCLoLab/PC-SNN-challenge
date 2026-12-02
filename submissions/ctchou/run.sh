#!/usr/bin/env bash
# bash run.sh <inputs.npz> <result.npz> -- read and write the .txt forms.
set -euo pipefail
# The folder this script is in, without forking: judge.py runs `bash run.sh`
# from inside it, so $0 often has no slash. $(dirname) cost about 2 ms.
case $0 in */*) here=${0%/*} ;; *) here=. ;; esac
# libgomp's idle threads, between parallel regions, sleep instead of
# spinning: its default spin collapses when anything else competes for a core
# (see the scheduling note in main.c). Training waits in its own barrier,
# which spins only briefly. Set before exec so the runtime sees it.
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-passive}"
exec "$here/pcsnn" run "${1%.npz}.txt" "${2%.npz}.txt"
