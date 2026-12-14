#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(realpath -m "${1:?new build directory required}")
[[ "$out" == "$root"/build/* ]]
mkdir "$out"
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
sha256sum --quiet -c - <<EOF
ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c  $hexkl/include/hexkl_micro.h
e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262  $lib
EOF
w() { wslpath -w "$1"; }
winsdk=$(w "$sdk")
includes=()
for d in "$root/src/dynamic/dsp" "$root/src/common" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do
    includes+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 -ffp-contract=off
    -fno-fast-math -fvisibility=hidden -ffunction-sections -fdata-sections -Wall -Wextra -Werror
    -DDECODER_BLOCK_T512_PREFILL_64 -DDECODER_BLOCK_T512_ATTN_BATCH=3 -DDECODER_BLOCK_T512_AV16_HMX)
"$tool/hexagon-clang.exe" "${flags[@]}" "${includes[@]}" -c "$(w "$root/tests/dynamic/unit/test_av16_hmx.c")" -o "$(w "$out/test.o")"
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
    -Wl,--gc-sections -o "$(w "$out/libav16test.so")" "$(w "$out/test.o")" "$(w "$lib")" -lc -lm
printf '%s\n' "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$winsdk\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
(cd "$out" && "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval --usefs "$(w "$out")" \
    --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
    "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
    "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
    "--./libav16test.so" > run.txt 2>&1) || true
grep -E "^AV16_HMX" "$out/run.txt" || { tail -30 "$out/run.txt"; exit 1; }
grep -q "^AV16_HMX cases=4 failed=0 unlock=0" "$out/run.txt"
