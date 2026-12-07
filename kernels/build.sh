#!/bin/bash
# Compile the optimized kernels to PTX text (one module per source file, as finch embeds them) and, for reading, to the
# machine code of both card families.
#   kernels/build.sh [sass] [-DNAME=VALUE ...]   -> scratch/build/NAME_sm80.ptx, NAME_sm90a.ptx (+ NAME_sm80.sm_86.sass,
#                                                   NAME_sm80.sm_90.sass: what an RTX 30 and an H100 run for the sm_80 text)
# Compilers as `./dev.sh ptx` of the host (DESIGN.md): the sm_80 text with CUDA 12.4 (PTX 8.4, what RTX drivers from
# 550 on accept), the sm_90a text with CUDA 13.0; NVCC_SM80 / NVCC_SM90A choose others. The two compilers generate
# different code from the same source, so both texts are tested and read.
# Run on a compute node (kernels/dev/job.sh kernels/build.sh).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${FINCH_BUILD:-$ROOT/scratch/build}
mkdir -p "$OUT"
export PATH=/usr/local/cuda/bin:$PATH
NVCC90=${NVCC_SM90A:-/usr/local/cuda/bin/nvcc}
NVCC80=${NVCC_SM80:-/software/gpu/cuda/12.4/bin/nvcc}; [ -x "$NVCC80" ] || NVCC80=$NVCC90
inc() { echo "$(dirname "$(dirname "$1")")/targets/x86_64-linux/include"; }
SASS=; [ "$1" = sass ] && { SASS=1; shift; }
for m in ${FINCH_FILES:-rows linear_mma attention reference}; do
    [ -f "$ROOT/kernels/$m.cu" ] || continue
    "$NVCC80" -ptx -O3 -std=c++17 -ccbin /usr/bin/g++ -arch=sm_80 -DFINCH_SM=80 "$@" -I "$(inc "$NVCC80")" -I"$ROOT/kernels" "$ROOT/kernels/$m.cu" -o "$OUT/${m}_sm80.ptx"
    "$NVCC90" -ptx -O3 -std=c++17 -ccbin /usr/bin/g++ -arch=sm_90a -DFINCH_SM=90 "$@" -I "$(inc "$NVCC90")" -I"$ROOT/kernels" "$ROOT/kernels/$m.cu" -o "$OUT/${m}_sm90a.ptx"
    # the product must not need the CUDA runtime library: no external symbols, no calls
    if grep -n -E '^\.extern|call(\.uni)? ' "$OUT/${m}_sm80.ptx" "$OUT/${m}_sm90a.ptx" | grep -v '\.extern \.shared'; then
        echo "error: $m references external code" >&2; exit 1
    fi
    echo "${m}_sm80.ptx: $(grep -c '^\.visible \.entry' "$OUT/${m}_sm80.ptx") entry points, $(wc -c < "$OUT/${m}_sm80.ptx") bytes, $(grep -m1 '^\.version' "$OUT/${m}_sm80.ptx"); sm90a: $(grep -m1 '^\.version' "$OUT/${m}_sm90a.ptx")"
    if [ -n "$SASS" ]; then
        for arch in sm_86 sm_90; do
            ptxas -arch=$arch -O3 "$OUT/${m}_sm80.ptx" -o "$OUT/${m}_sm80.$arch.cubin"
            nvdisasm -c -sf "$OUT/${m}_sm80.$arch.cubin" > "$OUT/${m}_sm80.$arch.sass"
        done
        ptxas -arch=sm_90a -O3 "$OUT/${m}_sm90a.ptx" -o "$OUT/${m}_sm90a.cubin"
        nvdisasm -c -sf "$OUT/${m}_sm90a.cubin" > "$OUT/${m}_sm90a.sass"
    fi
done
