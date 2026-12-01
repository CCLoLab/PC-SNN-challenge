#!/usr/bin/env bash
set -eu
export CUDA_MODULE_LOADING=LAZY
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "$(dirname -- "$0")/build/flylut" check "${1%.npz}.txt" "${2%.npz}.txt"
