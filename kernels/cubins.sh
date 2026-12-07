#!/bin/bash
# Assemble the embedded PTX texts (kernels/ptx) into the machine code finch also embeds (kernels/cubin), so that a card
# of either family loads its kernels at once instead of compiling them on its first run (DESIGN.md, "Kernel images"):
#   NAME_sm90a.cubin  from NAME_sm90a.ptx, CUDA 13.0's ptxas (the compiler of that text), for compute capability 9.0
#   NAME_sm80.cubin   from NAME_sm80.ptx, CUDA 12.4's ptxas (as the text: what RTX drivers from 550 on accept); it runs
#                     on every 8.x card (A100, RTX 30, RTX 40)
# Other cards (and a card whose driver rejects the machine code) compile the PTX text as before.
#   kernels/cubins.sh            rebuild       kernels/cubins.sh check   rebuild into a scratch folder and compare
# Run on a compute node after `./dev.sh ptx` (kernels/dev/job.sh kernels/cubins.sh).
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PTXAS90=${PTXAS_SM90A:-/usr/local/cuda/bin/ptxas}
PTXAS80=${PTXAS_SM80:-/software/gpu/cuda/12.4/bin/ptxas}
OUT=$ROOT/kernels/cubin
[ "$1" = check ] && OUT=$(mktemp -d)
mkdir -p "$OUT"
for p in "$ROOT"/kernels/ptx/*_sm90a.ptx; do
    m=$(basename "$p" _sm90a.ptx)
    "$PTXAS90" -arch=sm_90a -O3 "$p" -o "$OUT/${m}_sm90a.cubin"
    [ -f "$ROOT/kernels/ptx/${m}_sm80.ptx" ] || continue  # linear_sm90: Hopper only
    "$PTXAS80" -arch=sm_80 -O3 "$ROOT/kernels/ptx/${m}_sm80.ptx" -o "$OUT/${m}_sm80.cubin"
done
if [ "$1" = check ]; then
    bad=0
    for f in "$OUT"/*.cubin; do cmp -s "$f" "$ROOT/kernels/cubin/$(basename "$f")" || { echo "differs: $(basename "$f")"; bad=1; }; done
    [ "$(ls "$OUT" | wc -l)" = "$(ls "$ROOT/kernels/cubin" | wc -l)" ] || { echo "a different set of files"; bad=1; }
    rm -rf "$OUT"; [ $bad = 0 ] && echo "cubins match the PTX"; exit $bad
fi
ls -l "$OUT"
