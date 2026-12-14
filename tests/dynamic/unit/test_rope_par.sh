#!/usr/bin/env bash
# Build and run the part-split bias/RoPE job test on hexagon-sim. It must equal the serial loop bit for bit.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
out=$root/build/test_rope_par
mkdir -p "$out"
"$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -O2 -fno-fast-math -ffp-contract=off \
    -fno-vectorize -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror \
    -DDECODER_BLOCK_T512_PREP_WORKERS -DDECODER_BLOCK_T512_ROPE_PAR -DDECODER_BLOCK_QNT_EXACT \
    -I"$(wslpath -w "$root/src/dynamic/dsp")" -I"$(wslpath -w "$root/src/common")" \
    "$(wslpath -w "$root/tests/dynamic/unit/test_rope_par.c")" -lm -o "$(wslpath -w "$out/rope_par.elf")"
"$tool/hexagon-sim.exe" -mv73 "$(wslpath -w "$out/rope_par.elf")" > "$out/rope_par.txt" 2>&1 || true
cat "$out/rope_par.txt"
grep -q "^rope_par cases=[0-9]* failed=0" "$out/rope_par.txt"
echo "ROPE_PAR_SIM PASS"
