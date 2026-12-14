#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(realpath -m "${1:?new build directory required}")
[[ "$out" == "$root"/build/* ]]
mkdir "$out"
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
includes=()
for d in "$root/src/dynamic/dsp" "$root/src/common" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt"; do
    includes+=("-I$(wslpath -w "$d")")
done
"$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -mhmx -O2 -fno-fast-math -ffp-contract=off \
    -ffunction-sections -fdata-sections -Wl,--gc-sections -std=gnu99 -Wall -Wextra -Werror \
    -DDECODER_BLOCK_T512_ATTN_BATCH=3 -DDECODER_BLOCK_T512_PREFILL_64 -DDECODER_BLOCK_T512_AV16_HMX \
    "${includes[@]}" "$(wslpath -w "$root/tests/dynamic/unit/test_av16_pack.c")" \
    "$(wslpath -w "$root/src/dynamic/dsp/quantize_amax.c")" \
    "$(wslpath -w "$root/src/dynamic/dsp/quantize_values.c")" -lm -o "$(wslpath -w "$out/test.elf")"
"$tool/hexagon-sim.exe" -mv73 "$(wslpath -w "$out/test.elf")" > "$out/run.txt" 2>&1
cat "$out/run.txt"
grep -q "^av16_pack failed=0" "$out/run.txt"
