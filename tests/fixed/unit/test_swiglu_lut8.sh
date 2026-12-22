#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
# tests/fixed/unit is three levels below the repository root.
out=$root/build/r7-swiglu-lut8-isolated
mkdir -p "$out"
flags=(-DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER -DDECODER_BLOCK_FIXED_T512_SWIGLU_HVX
       -DDECODER_BLOCK_FIXED_T512_SWIGLU_OPT)
common=(-O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections -Wall -Wextra -Werror)
src=$root/tests/fixed/unit/test_swiglu_lut8.c
for variant in control lut8; do
    extra=()
    [[ $variant != lut8 ]] || extra+=(-DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT8)
    gcc -std=c11 "${common[@]}" "${flags[@]}" "${extra[@]}" -I"$root/src/fixed/dsp" \
        "$src" "$root/src/fixed/dsp/fixed_kernels.c" -Wl,--gc-sections -lm -o "$out/host-$variant"
    "$out/host-$variant" | tee "$out/host-$variant.log"
done
[[ ${1:-} != --host-only ]] || exit 0
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
w() { wslpath -w "$1"; }
variants=(control lut8 profile-control profile-lut8)
[[ ${1:-} != --profile-only ]] || variants=(profile-control profile-lut8)
for variant in "${variants[@]}"; do
    extra=()
    [[ $variant != *lut8 ]] || extra+=(-DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT8)
    test_source=$src
    if [[ $variant == profile-* ]]; then
        extra+=(-DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE)
        test_source=$root/tests/fixed/unit/test_swiglu_lut_profile.c
    fi
    "$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -std=gnu99 \
        "${common[@]}" -Wno-unused-function "${flags[@]}" "${extra[@]}" -I"$(w "$root/src/fixed/dsp")" \
        "$(w "$test_source")" "$(w "$root/src/fixed/dsp/fixed_kernels.c")" \
        -Wl,--gc-sections -lm -o "$(w "$out/$variant.elf")"
    "$tool/hexagon-llvm-objdump.exe" -d "$(w "$out/$variant.elf")" > "$out/$variant.disasm"
    (cd "$out" && timeout 300 "$tool/hexagon-sim.exe" -mv73 "$variant.elf" --) > "$out/$variant.log" 2>&1
    tr -d '\r' < "$out/$variant.log" | grep -E '^SWIGLU_LUT(8|_PROFILE) PASS '
done
