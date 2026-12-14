#!/usr/bin/env bash
# Tail probe device run: per-output-value cost of the scalar tail against a vectorized INT32 tail.
# Needs the Hexagon SDK, a root device and an explicit transport; not part of run_all.sh.
# Usage: bash tests/dynamic/probes/tail_probe/run_device.sh build/<new directory> <adb transport id>
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
adb=${ADB:-/mnt/d/platform-tools_r33.0.2-windows/platform-tools/adb.exe}
runner=$sdk/libs/run_main_on_hexagon/ship
out=$(realpath -m "${1:?output directory}")
transport=${2:?adb transport id}
mkdir "$out"

w() { wslpath -w "$1"; }
include=()
for d in "$root/src/dynamic/dsp" "$root/src/common" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do
    include+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fPIC -fno-fast-math -ffp-contract=off -fno-vectorize
    -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror)

objects=()
for source in "$root/tests/dynamic/probes/tail_probe/probe.c" "$root/src/dynamic/dsp/scale_output.c"; do
    object=$out/$(basename "$source" .c).o
    "$tool/hexagon-clang.exe" "${flags[@]}" "${include[@]}" -c "$(w "$source")" -o "$(w "$object")"
    objects+=("$(w "$object")")
done
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
    -o "$(w "$out/libtail.so")" "${objects[@]}" -lc -lm
{
    printf 'source_commit %s\ndsp_flags %s\n' "$(git -C "$root" rev-parse HEAD)" "${flags[*]}"
    sha256sum "$root/tests/dynamic/probes/tail_probe/probe.c" "$root/src/dynamic/dsp/scale_output.c" \
        "$out/libtail.so"
} > "$out/identity.txt"

remote=/data/local/tmp/qcs_tail_probe_$$_$(date +%s)
dev() { "$adb" -t "$transport" "$@" < /dev/null; }
dev shell "getprop ro.soc.model; getprop ro.build.fingerprint" | tr -d '\r' > "$out/device.txt"
grep -qx QCS8550 "$out/device.txt"
dev shell "mkdir $remote"
trap 'dev shell "rm -rf $remote"' EXIT
for file in "$runner/android_aarch64/run_main_on_hexagon" "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so" \
    "$out/libtail.so"; do
    dev push "$(w "$file")" "$remote/" > /dev/null
done
dev shell "chmod 755 $remote/run_main_on_hexagon"

for shape in "32 4864" "32 896" "8 4864"; do
    name=tail-$(echo "$shape" | tr ' ' '-')
    mkdir "$out/$name"
    dev shell "cd $remote && ADSP_LIBRARY_PATH=$remote timeout 300 ./run_main_on_hexagon 3 $remote/libtail.so \
        $remote/report.txt tail $shape > runner.log 2>&1" || true
    dev pull "$remote/report.txt" "$(w "$out/$name/report.txt")" > /dev/null
    cat "$out/$name/report.txt"
done
