#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(mktemp -d "$root/build/fixed-input-dynamic-guard.XXXXXX")
trap 'rm -rf "$out"' EXIT

flags=(-DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_INPUT_HVX
       -DDECODER_BLOCK_FIXED_T512_INPUT_ENCODE_HVX -DDECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD
       -DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL)
gcc -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
    "${flags[@]}" -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_input_dynamic_guard.c" \
    -lm -o "$out/test-host"
"$out/test-host"

sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
w() { wslpath -w "$1"; }
includes=()
for directory in "$root/src/common" "$root/src/fixed/dsp" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do
    includes+=("-I$(w "$directory")")
done
target_flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -fPIC -O2 -std=gnu99
              -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror "${flags[@]}")
objects=()
for source in "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/common/linear_hvx.c" \
              "$root/tests/fixed/unit/test_fixed_input_dynamic_guard.c"; do
    object=$out/$(basename "$source" .c).o
    "$tool/hexagon-clang.exe" "${target_flags[@]}" "${includes[@]}" \
        -c "$(w "$source")" -o "$(w "$object")"
    objects+=("$(w "$object")")
done
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared \
    -Wl,-Bsymbolic -Wl,--no-threads -o "$(w "$out/input-guard.so")" "${objects[@]}" -lc -lm
printf '%s\n' \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$(w "$sdk")\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
if ! (cd "$out" && timeout 300 "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval \
    --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 \
    --rtos "$(w "$out/osam.cfg")" \
    "$(w "$sdk")\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
    "$(w "$sdk")\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
    --./input-guard.so > input-guard.log 2>&1); then
    tr -d '\r' < "$out/input-guard.log" >&2
    exit 1
fi
tr -d '\r' < "$out/input-guard.log" | grep -q '^FIXED_INPUT_DYNAMIC_GUARD_UNIT PASS '
echo "fixed input dynamic guard Host + V73 simulator: PASS"
