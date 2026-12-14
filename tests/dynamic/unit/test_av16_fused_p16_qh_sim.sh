#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(realpath -m "${1:?new build directory required}")
[[ "$out" == "$root"/build/* ]]
mkdir "$out"
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
qh_hvx=$sdk/libs/qhl_hvx/prebuilt/hexagon_toolv19_v73/libqhmath_hvx.a
qh=$sdk/libs/qhl/prebuilt/hexagon_toolv19_v73/libqhmath.a
sha256sum --quiet -c - <<EOF
1372502c7373173ba5d1e7ed604b35df03011aa5846250c65fc58e0a01d7eb9c  $sdk/libs/qhl_hvx/inc/qhmath_hvx/qhmath_hvx.h
7d2395e46d0f54d2b614296922ad1c6de20d0321b1255a889e97468b3b3525ef  $qh_hvx
528742f61525a7ab62fd60c9af4ea811cf5843ee36a9a4bbc1f1f5b8c3e7a6fb  $qh
EOF
w() { wslpath -w "$1"; }
winsdk=$(w "$sdk")
detail=()
case ${2:-baseline} in
    detail) detail=(-DAV16_PROFILE_TEST -DAV16_DETAIL_TEST -DDECODER_BLOCK_PROFILE
                   -DDECODER_BLOCK_T512_AV16_TIMING -DDECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL) ;;
    baseline) ;;
    *) echo "expected detail or baseline" >&2; exit 2 ;;
esac
includes=()
for d in "$root/src/dynamic/dsp" "$root/src/common" "$sdk/libs/qhl_hvx/inc" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do includes+=("-I$(w "$d")"); done
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -mhvx-length=128B -fPIC -O2 -std=gnu99 \
    -ffp-contract=off -fno-fast-math -fno-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
    -Wno-unused-function -DAV16_QHMATH_REAL -DDECODER_BLOCK_T512_ATTN_BATCH=3 \
    -DDECODER_BLOCK_T512_PREFILL_64 -DDECODER_BLOCK_T512_SOFTMAX_HVX -DDECODER_BLOCK_T512_AV16_HMX \
    -DDECODER_BLOCK_T512_AV16_P16_HVX -DDECODER_BLOCK_T512_AV16_FUSED_P16 "${detail[@]}" "${includes[@]}" \
    -c "$(w "$root/tests/dynamic/unit/test_av16_fused_p16.c")" -o "$(w "$out/test.o")"
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
    -o "$(w "$out/libtest.so")" "$(w "$out/test.o")" "$(w "$qh_hvx")" "$(w "$qh")" -lc -lm
printf '%s\n' "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$winsdk\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
(cd "$out" && "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval --usefs "$(w "$out")" \
    --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
    "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
    "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
    --./libtest.so > run.txt 2>&1) || true
grep -E '^av16_fused_p16' "$out/run.txt" || { tail -30 "$out/run.txt"; exit 1; }
grep -q "^av16_fused_p16 shapes=512 .* failed=0" "$out/run.txt"
grep -q 'Main() returned 0:' "$out/run.txt"
