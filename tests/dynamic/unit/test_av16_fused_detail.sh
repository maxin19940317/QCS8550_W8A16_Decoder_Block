#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(realpath -m "${1:?new build directory required}")
[[ "$out" == "$root"/build/* ]]
mkdir "$out"
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
detail=()
case ${2:-detail} in
    detail) detail=(-DAV16_DETAIL_TEST -DDECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL) ;;
    baseline) ;;
    *) echo "expected detail or baseline" >&2; exit 2 ;;
esac
"$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -O2 -fno-fast-math -ffp-contract=off \
    -fno-vectorize -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror -Wno-unused-function \
    -DAV16_PROFILE_TEST -DDECODER_BLOCK_PROFILE -DDECODER_BLOCK_T512_AV16_TIMING \
    -DDECODER_BLOCK_T512_ATTN_BATCH=3 -DDECODER_BLOCK_T512_PREFILL_64 -DDECODER_BLOCK_T512_SOFTMAX_HVX \
    -DDECODER_BLOCK_T512_AV16_HMX -DDECODER_BLOCK_T512_AV16_P16_HVX \
    -DDECODER_BLOCK_T512_AV16_FUSED_P16 "${detail[@]}" \
    -I"$(wslpath -w "$root/src/dynamic/dsp")" -I"$(wslpath -w "$root/src/common")" \
    -I"$(wslpath -w "$sdk/libs/qhl_hvx/inc")" \
    "$(wslpath -w "$root/tests/dynamic/unit/test_av16_fused_p16.c")" -lm -o "$(wslpath -w "$out/test.elf")"
"$tool/hexagon-sim.exe" -mv73 "$(wslpath -w "$out/test.elf")" > "$out/run.txt" 2>&1
cat "$out/run.txt"
grep -q "^av16_fused_p16 shapes=512 .* failed=0" "$out/run.txt"
