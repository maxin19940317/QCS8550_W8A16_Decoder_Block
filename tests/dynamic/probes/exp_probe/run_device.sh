#!/usr/bin/env bash
# Compare qhmath_hvx_exp_af with device libm expf and measure both on QCS8550.
# Usage: bash tests/dynamic/probes/exp_probe/run_device.sh build/<new directory> <adb transport id>
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
qh_hvx=$sdk/libs/qhl_hvx/prebuilt/hexagon_toolv19_v73/libqhmath_hvx.a
qh=$sdk/libs/qhl/prebuilt/hexagon_toolv19_v73/libqhmath.a
adb=${ADB:-/mnt/d/platform-tools_r33.0.2-windows/platform-tools/adb.exe}
runner=$sdk/libs/run_main_on_hexagon/ship
out=$(realpath -m "${1:?output directory}")
transport=${2:?adb transport id}
mkdir "$out"

sha256sum --quiet -c - <<SUMS
1372502c7373173ba5d1e7ed604b35df03011aa5846250c65fc58e0a01d7eb9c  $sdk/libs/qhl_hvx/inc/qhmath_hvx/qhmath_hvx.h
7d2395e46d0f54d2b614296922ad1c6de20d0321b1255a889e97468b3b3525ef  $qh_hvx
528742f61525a7ab62fd60c9af4ea811cf5843ee36a9a4bbc1f1f5b8c3e7a6fb  $qh
SUMS

w() { wslpath -w "$1"; }
include=()
for d in "$sdk/libs/qhl_hvx/inc" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do
    include+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fPIC -fno-fast-math -ffp-contract=off
    -fno-vectorize -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror)
source=$root/tests/dynamic/probes/exp_probe/probe.c
"$tool/hexagon-clang.exe" "${flags[@]}" "${include[@]}" -c "$(w "$source")" -o "$(w "$out/probe.o")"
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
    -o "$(w "$out/libexpprobe.so")" "$(w "$out/probe.o")" "$(w "$qh_hvx")" "$(w "$qh")" -lc -lm
"$tool/hexagon-llvm-objdump.exe" -d "$(w "$out/libexpprobe.so")" > "$out/disassembly.txt"
{
    printf 'source_commit %s\ndsp_flags %s\n' "$(git -C "$root" rev-parse HEAD)" "${flags[*]}"
    sha256sum "$source" "$sdk/libs/qhl_hvx/inc/qhmath_hvx/qhmath_hvx.h" "$qh_hvx" "$qh" "$out/libexpprobe.so"
} > "$out/identity.txt"

remote=/data/local/tmp/qcs_exp_probe_$$_$(date +%s)
dev() { "$adb" -t "$transport" "$@" < /dev/null; }
dev shell "getprop ro.soc.model; getprop ro.build.fingerprint" | tr -d '\r' > "$out/device.txt"
grep -qx QCS8550 "$out/device.txt"
dev shell "mkdir $remote"
trap 'dev shell "rm -rf $remote"' EXIT
for file in "$runner/android_aarch64/run_main_on_hexagon" \
    "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so" "$out/libexpprobe.so"; do
    dev push "$(w "$file")" "$remote/" > /dev/null
done
dev shell "chmod 755 $remote/run_main_on_hexagon"
dev shell "cd $remote && ADSP_LIBRARY_PATH=$remote timeout 300 ./run_main_on_hexagon 3 \
    $remote/libexpprobe.so $remote/report.txt > runner.log 2>&1" || true
dev pull "$remote/report.txt" "$(w "$out/report.txt")" > /dev/null || {
    dev shell "cat $remote/runner.log" | tr -d '\r' > "$out/runner.txt"
    cat "$out/runner.txt"
    exit 1
}
cat "$out/report.txt"
grep -q '^EXP_PROBE completed=1 ' "$out/report.txt"
echo "EXP_PROBE_DEVICE PASS"
