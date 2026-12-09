#!/usr/bin/env bash
# Build and run the attention kernel test on hexagon-sim.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
out=$root/build/test_attn_hvx
mkdir -p "$out"
"$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -O2 -fno-fast-math -ffp-contract=off \
    -fno-vectorize -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror \
    -I"$(wslpath -w "$root/src/dynamic/dsp")" -I"$(wslpath -w "$root/src/common")" \
    "$(wslpath -w "$root/tests/dynamic/unit/test_attention_hvx.c")" -lm -o "$(wslpath -w "$out/test.elf")"
# The simulator does not forward the program status, so the summary line decides.
"$tool/hexagon-sim.exe" -mv73 "$(wslpath -w "$out/test.elf")" > "$out/run.txt" 2>&1
cat "$out/run.txt"
grep -q "^attn_hvx cases=64 failed=0" "$out/run.txt"
grep -q "^attn_split cases=8 failed=0" "$out/run.txt"
