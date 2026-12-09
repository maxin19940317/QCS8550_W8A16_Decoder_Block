#!/usr/bin/env bash
# 固定路线 HMX 探针（注意力与投影 T=1）真机运行（run_main_on_hexagon，unsigned PD）。只写设备上本次新建的目录，结束后删除。
# 用法：bash tests/fixed/probes/hmx_fixed_probe/run_device.sh build/<新目录> <adb transport id>
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
adb=${ADB:-/mnt/d/platform-tools_r33.0.2-windows/platform-tools/adb.exe}
runner=$sdk/libs/run_main_on_hexagon/ship
sha256sum --quiet -c - <<SUMS
ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c  $hexkl/include/hexkl_micro.h
e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262  $lib
SUMS
out=$(realpath -m "${1:?output directory}")
transport=${2:?adb transport id}
mkdir "$out"

w() { wslpath -w "$1"; }
include=()
for d in "$root/src/common" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" "$sdk/rtos/qurt/computev73/include" \
    "$sdk/rtos/qurt/computev73/include/qurt" "$sdk/rtos/qurt/computev73/include/posix"; do
    include+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 -ffp-contract=off -fno-fast-math
    -Wall -Wextra -Werror)
objects=()
for source in "$root/src/common/linear_hvx.c" "$root/tests/fixed/probes/hmx_fixed_probe/probe.c"; do
    object=$out/$(basename "$source" .c).o
    "$tool/hexagon-clang.exe" "${flags[@]}" "${include[@]}" -c "$(w "$source")" -o "$(w "$object")"
    objects+=("$(w "$object")")
done
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
    -o "$(w "$out/libfxpprobe.so")" "${objects[@]}" "$(w "$lib")" -lc

"$tool/hexagon-llvm-objdump.exe" -d "$(w "$out/libfxpprobe.so")" > "$out/disassembly.txt"
{
    printf 'source_commit %s\ndsp_flags %s\n' "$(git -C "$root" rev-parse HEAD)" "${flags[*]}"
    sha256sum "$root/tests/fixed/probes/hmx_fixed_probe/probe.c" "$root/src/common/linear_hvx.c" "$lib" "$out/libfxpprobe.so"
} > "$out/identity.txt"

remote=/data/local/tmp/qcs_fxp_probe_$$_$(date +%s)
dev() { "$adb" -t "$transport" "$@"; }
dev shell "getprop ro.soc.model; getprop ro.build.fingerprint" | tr -d '\r' > "$out/device.txt"
grep -qx QCS8550 "$out/device.txt"
dev shell "mkdir $remote"
trap 'dev shell "rm -rf $remote"' EXIT
dev push "$(w "$runner/android_aarch64/run_main_on_hexagon")" "$remote/" > /dev/null
dev push "$(w "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so")" "$remote/" > /dev/null
dev push "$(w "$out/libfxpprobe.so")" "$remote/" > /dev/null
dev shell "cd $remote && chmod 755 run_main_on_hexagon && ADSP_LIBRARY_PATH=$remote timeout 600 ./run_main_on_hexagon 3 libfxpprobe.so $remote/report.txt" \
    | tr -d '\r' > "$out/runner.txt" || true
dev pull "$remote/report.txt" "$(w "$out/report.txt")" > /dev/null || { cat "$out/runner.txt"; exit 1; }
cat "$out/report.txt"
grep -q "^FXP_PROBE cases=12 failed=0 setup=0 unlock=0" "$out/report.txt"
echo "FXP_PROBE_DEVICE PASS"
