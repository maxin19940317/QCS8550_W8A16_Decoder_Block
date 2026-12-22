#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(mktemp -d "$root/build/r7-input-domain-report.XXXXXX")
echo "INPUT_DOMAIN report artifacts: $out"
flags=(-DDECODER_BLOCK_FIXED_T512_INPUT_HVX -DDECODER_BLOCK_FIXED_T512_INPUT_ENCODE_HVX
       -DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL -DDECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD)
common=(-O2 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections -Wall -Wextra -Werror)
src=$root/tests/fixed/unit/test_fixed_input_domain.c
gcc -std=c11 "${common[@]}" "${flags[@]}" -I"$root/src/fixed/dsp" \
    "$src" -Wl,--gc-sections -lm -o "$out/host-report"
"$out/host-report" "$out/host-report.txt" > "$out/host-stdout.log"
cmp "$out/host-report.txt" "$out/host-stdout.log"
"$out/host-report" > "$out/host-noarg.log"
cmp "$out/host-report.txt" "$out/host-noarg.log"
if "$out/host-report" "$out/missing/report.txt" > "$out/host-badpath.log" 2>&1; then
    echo 'missing report directory unexpectedly accepted' >&2; exit 1
fi
grep -q 'report != NULL' "$out/host-badpath.log"
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
w() { wslpath -w "$1"; }
includes=()
for directory in "$root/src/fixed/dsp" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do
    includes+=("-I$(w "$directory")")
done
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -mhvx-length=128B -fPIC -std=gnu99 \
    "${common[@]}" "${flags[@]}" "${includes[@]}" -c "$(w "$src")" -o "$(w "$out/input-domain-report.o")"
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared \
    -Wl,-Bsymbolic -Wl,--no-threads -Wl,--gc-sections \
    "$(w "$out/input-domain-report.o")" -lc -lm -o "$(w "$out/input-domain-report.so")"
"$tool/hexagon-llvm-objdump.exe" -d "$(w "$out/input-domain-report.so")" > "$out/input-domain-report.disasm"
sha256sum "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_kernels.h" \
    "$root/src/fixed/dsp/fixed_profile.h" "$src" "$0" "$out/input-domain-report.so" > "$out/identity.sha256"
printf '%s\n' \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$(w "$sdk")\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
(cd "$out" && timeout 300 "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval \
    --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 \
    --rtos "$(w "$out/osam.cfg")" \
    "$(w "$sdk")\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
    "$(w "$sdk")\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
    --./input-domain-report.so ./input-domain-report.txt) > "$out/sim.log" 2>&1
tr -d '\r' < "$out/input-domain-report.txt" | grep -x \
    'INPUT_DOMAIN PASS cases=1412 codes=57124 eligible=673 rejected=739 hvx=1 audit=0'
echo 'INPUT_DOMAIN optional report Host + V73 shared library: PASS'
