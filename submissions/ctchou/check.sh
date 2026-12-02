#!/usr/bin/env bash
# bash check.sh <check.npz> <check_out.npz> -- read and write the .txt forms.
set -euo pipefail
# The folder this script is in, without forking: judge.py runs `bash run.sh`
# from inside it, so $0 often has no slash. $(dirname) cost about 2 ms.
case $0 in */*) here=${0%/*} ;; *) here=. ;; esac
exec "$here/pcsnn" check "${1%.npz}.txt" "${2%.npz}.txt"
