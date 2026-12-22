#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$root/build/r7-input-domain-20261218
mkdir -p "$out"
flags=(-DDECODER_BLOCK_FIXED_T512_INPUT_HVX -DDECODER_BLOCK_FIXED_T512_INPUT_ENCODE_HVX
       -DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL)
common=(-O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections -Wall -Wextra -Werror)
src=$root/tests/fixed/unit/test_fixed_input_domain.c
for mode in fixed dynamic; do
    extra=()
    [[ $mode != dynamic ]] || extra+=(-DDECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD)
    gcc -std=c11 "${common[@]}" "${flags[@]}" "${extra[@]}" -I"$root/src/fixed/dsp" \
        "$src" -Wl,--gc-sections -lm -o "$out/host-$mode"
    "$out/host-$mode" | tee "$out/host-$mode.log"
done
[[ ${1:-} != --host-only ]] || exit 0
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
w() { wslpath -w "$1"; }
for mode in fixed dynamic audit; do
    extra=()
    [[ $mode == fixed ]] || extra+=(-DDECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD)
    [[ $mode != audit ]] || extra+=(-DFIXED_INPUT_DOMAIN_AUDIT)
    "$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -std=gnu99 \
        "${common[@]}" "${flags[@]}" "${extra[@]}" -I"$(w "$root/src/fixed/dsp")" \
        "$(w "$src")" -Wl,--gc-sections -lm -o "$(w "$out/$mode.elf")"
    "$tool/hexagon-llvm-objdump.exe" -d "$(w "$out/$mode.elf")" > "$out/$mode.disasm"
    (cd "$out" && timeout 300 "$tool/hexagon-sim.exe" -mv73 "$mode.elf" --) > "$out/$mode.log" 2>&1
    tr -d '\r' < "$out/$mode.log" | grep '^INPUT_DOMAIN PASS '
done
mkdir -p "$out/mutation"
sed 's/vx = Q6_V_vmux_QVV(input_domain, vx, zero);/\/\* Test mutation: skip operand sanitization. \*\//' \
    "$root/src/fixed/dsp/fixed_kernels.c" > "$out/mutation/fixed_kernels.c"
"$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -std=gnu99 \
    "${common[@]}" "${flags[@]}" -DDECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD \
    -DFIXED_INPUT_DOMAIN_AUDIT -I"$(w "$out/mutation")" -I"$(w "$root/src/fixed/dsp")" \
    "$(w "$src")" -Wl,--gc-sections -lm -o "$(w "$out/mutation.elf")"
if (cd "$out" && timeout 300 "$tool/hexagon-sim.exe" -mv73 mutation.elf --) > "$out/mutation.log" 2>&1; then
    : # Some simulator configurations do not propagate the simulated exit code.
fi
grep -q 'INPUT_DOMAIN FAIL.*fabs((double)av\[i\])' "$out/mutation.log"
if grep -q '^INPUT_DOMAIN PASS ' "$out/mutation.log"; then exit 1; fi
echo 'INPUT_DOMAIN pre-operation sanitization mutation: KILLED'
