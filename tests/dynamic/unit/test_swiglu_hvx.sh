#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
qh_hvx=$sdk/libs/qhl_hvx/prebuilt/hexagon_toolv19_v73/libqhmath_hvx.a
qh=$sdk/libs/qhl/prebuilt/hexagon_toolv19_v73/libqhmath.a
if [[ -n ${DECODER_BLOCK_TEST_OUTPUT:-} ]]; then
    out=$DECODER_BLOCK_TEST_OUTPUT
    mkdir "$out"
else
    out=$root/build/test-swiglu-hvx
    rm -rf "$out"
    mkdir -p "$out"
fi
w() { wslpath -w "$1"; }
includes=("-I$(w "$root/src/dynamic/dsp")" "-I$(w "$root/src/common")"
          "-I$(w "$sdk/libs/qhl_hvx/inc")" "-I$(w "$sdk/incs")" "-I$(w "$sdk/incs/stddef")"
          "-I$(w "$sdk/rtos/qurt/computev73/include")" "-I$(w "$sdk/rtos/qurt/computev73/include/qurt")"
          "-I$(w "$sdk/rtos/qurt/computev73/include/posix")")
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fPIC -fno-fast-math -ffp-contract=off
       -fno-vectorize -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror)
"$tool/hexagon-clang.exe" "${flags[@]}" "${includes[@]}" -c \
    "$(w "$root/tests/dynamic/unit/test_swiglu_hvx.c")" -o "$(w "$out/test.o")"
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
    -o "$(w "$out/libtest.so")" "$(w "$out/test.o")" "$(w "$qh_hvx")" "$(w "$qh")" -lc -lm
printf "%s\n" \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf "%s\n" "$(w "$sdk")\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
(cd "$out" && "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval --usefs "$(w "$out")" \
    --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
    "$(w "$sdk")\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
    "$(w "$sdk")\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
    --./libtest.so > report.txt 2>&1)
tr -d "\r" < "$out/report.txt" | grep -E "^(SWIGLU_HVX)"
tr -d "\r" < "$out/report.txt" | grep -q "^SWIGLU_HVX PASS$"
