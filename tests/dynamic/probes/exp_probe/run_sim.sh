#!/usr/bin/env bash
# Compare qhmath_hvx_exp_af with device libm expf on the v73 QuRT simulator.
# Usage: bash tests/dynamic/probes/exp_probe/run_sim.sh build/<new directory>
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
qh_hvx=$sdk/libs/qhl_hvx/prebuilt/hexagon_toolv19_v73/libqhmath_hvx.a
qh=$sdk/libs/qhl/prebuilt/hexagon_toolv19_v73/libqhmath.a
out=$(realpath -m "${1:?output directory}")
mkdir "$out"

sha256sum --quiet -c - <<SUMS
1372502c7373173ba5d1e7ed604b35df03011aa5846250c65fc58e0a01d7eb9c  $sdk/libs/qhl_hvx/inc/qhmath_hvx/qhmath_hvx.h
7d2395e46d0f54d2b614296922ad1c6de20d0321b1255a889e97468b3b3525ef  $qh_hvx
528742f61525a7ab62fd60c9af4ea811cf5843ee36a9a4bbc1f1f5b8c3e7a6fb  $qh
SUMS

w() { wslpath -w "$1"; }
winsdk=$(w "$sdk")
include=()
for d in "$sdk/libs/qhl_hvx/inc" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do
    include+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fPIC -fno-fast-math -ffp-contract=off
    -fno-vectorize -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror -DEXP_PROBE_SIM)
source=$root/tests/dynamic/probes/exp_probe/probe.c
"$tool/hexagon-clang.exe" "${flags[@]}" "${include[@]}" -c "$(w "$source")" -o "$(w "$out/probe.o")"
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
    -o "$(w "$out/libexpprobe.so")" "$(w "$out/probe.o")" "$(w "$qh_hvx")" "$(w "$qh")" -lc -lm

printf '%s\n' "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$winsdk\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
(cd "$out" && "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval --usefs "$(w "$out")" \
    --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
    "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
    "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
    --./libexpprobe.so > report.txt 2>&1) || true
grep -E '^(ACCURACY|PERF|EXP_PROBE)' "$out/report.txt"
grep -q '^EXP_PROBE completed=1 ' "$out/report.txt"
echo "EXP_PROBE_SIM PASS"
