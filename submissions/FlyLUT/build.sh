#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

cxx=${CXX:-g++}
nvcc=${NVCC:-nvcc}
arch=${CUDA_ARCH:-}
if [[ -z $arch ]]; then
    case "$(uname -m)" in
        aarch64)
            arch=sm_87
            ;;
        x86_64)
            if command -v nvidia-smi >/dev/null 2>&1; then
                cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.\r ')
                if [[ -n $cap ]] && "$nvcc" "-arch=sm_${cap}" --dryrun -x cu /dev/null >/dev/null 2>&1; then
                    arch="sm_${cap}"
                fi
            fi
            if [[ -z $arch ]]; then
                for fallback in compute_89 compute_86 compute_80 sm_80; do
                    if "$nvcc" "-arch=$fallback" --dryrun -x cu /dev/null >/dev/null 2>&1; then
                        arch=$fallback
                        break
                    fi
                done
            fi
            if [[ -z $arch ]]; then
                echo "Could not determine a supported CUDA_ARCH for $nvcc" >&2
                exit 1
            fi
            ;;
        *)
            echo "Set CUDA_ARCH for this host" >&2
            exit 1
            ;;
    esac
fi

echo "Host compiler: $cxx"
"$cxx" --version
echo "CUDA compiler: $nvcc, target: $arch"
"$nvcc" --version

rm -rf build
mkdir -p build

cxx_flags=(-std=c++17 -O3 -pthread -Wall -Wextra -Wpedantic -Isrc)
cuda_flags=(-std=c++17 -O3 -ccbin "$cxx" -Xcompiler -pthread "-arch=$arch" -Isrc)

"$cxx" "${cxx_flags[@]}" -c src/io.cpp -o build/io.o &
pid_io=$!
"$cxx" "${cxx_flags[@]}" -c src/main.cpp -o build/main.o &
pid_main=$!

"$nvcc" "${cuda_flags[@]}" -c src/engine.cu -o build/engine.o
wait "$pid_io"
wait "$pid_main"

"$nvcc" "${cuda_flags[@]}" build/main.o build/io.o build/engine.o -o build/flylut
