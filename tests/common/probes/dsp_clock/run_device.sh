#!/usr/bin/env bash
# DSP 时钟探针真机运行：对每个电压档（不投票、SVS_PLUS、NOM、TURBO、MAX）各起一次进程，分别带和不带 HMX 上电，
# 同时用 SDK 的 sysMonApp 采 CDSP 的 Q6 时钟与总线（BIMC）时钟。
# 需要 root 设备、Hexagon SDK 与 HexKL，不进 run_all.sh。只写设备上本次新建的目录和 /sdcard/sysmon_cdsp.bin。
# 用法：bash tests/common/probes/dsp_clock/run_device.sh build/<新目录> <adb transport id>
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
adb=${ADB:-/mnt/d/platform-tools_r33.0.2-windows/platform-tools/adb.exe}
runner=$sdk/libs/run_main_on_hexagon/ship
sysmon=$sdk/tools/utils/sysmon
sha256sum --quiet -c - <<SUMS
ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c  $hexkl/include/hexkl_micro.h
e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262  $lib
SUMS
out=$(realpath -m "${1:?output directory}")
transport=${2:?adb transport id}
load=${CLOCK_PROBE_SECONDS:-10}
mkdir "$out"

w() { wslpath -w "$1"; }
include=()
for d in "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" "$sdk/rtos/qurt/computev73/include" \
    "$sdk/rtos/qurt/computev73/include/qurt" "$sdk/rtos/qurt/computev73/include/posix"; do
    include+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -O2 -fPIC -fno-fast-math -ffp-contract=off -fno-vectorize
    -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror)
"$tool/hexagon-clang.exe" "${flags[@]}" "${include[@]}" -c "$(w "$root/tests/common/probes/dsp_clock/probe.c")" -o "$(w "$out/probe.o")"
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
    -o "$(w "$out/libclock.so")" "$(w "$out/probe.o")" "$(w "$lib")" -lc -lm
{
    printf 'source_commit %s\ndsp_flags %s\nload_seconds %s\n' "$(git -C "$root" rev-parse HEAD)" "${flags[*]}" "$load"
    sha256sum "$root/tests/common/probes/dsp_clock/probe.c" "$lib" "$out/libclock.so" "$sysmon/sysMonApp"
} > "$out/identity.txt"

remote=/data/local/tmp/qcs_clock_$$_$(date +%s)
dev() { "$adb" -t "$transport" "$@" < /dev/null; }
dev shell "getprop ro.soc.model; getprop ro.build.fingerprint" | tr -d '\r' > "$out/device.txt"
grep -qx QCS8550 "$out/device.txt"
dev shell "mkdir $remote"
trap 'dev shell "rm -rf $remote /sdcard/sysmon_cdsp.bin"' EXIT
for file in "$runner/android_aarch64/run_main_on_hexagon" "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so" \
    "$sysmon/sysMonApp" "$out/libclock.so"; do
    dev push "$(w "$file")" "$remote/" > /dev/null
done
dev shell "chmod 755 $remote/run_main_on_hexagon $remote/sysMonApp"

measure() {  # 名称 探针参数...
    local name=$1
    shift
    mkdir "$out/$name"
    dev shell "cd $remote && rm -f /sdcard/sysmon_cdsp.bin report.txt && \
        { ./sysMonApp profiler --q6 cdsp --duration $((load + 5)) > sysmon.log 2>&1 & sleep 2; \
          ADSP_LIBRARY_PATH=$remote timeout 120 ./run_main_on_hexagon 3 libclock.so $remote/report.txt $* > runner.log 2>&1; wait; }"
    dev pull "$remote/report.txt" "$(w "$out/$name/report.txt")" > /dev/null
    dev pull /sdcard/sysmon_cdsp.bin "$(w "$out/$name/sysmon.bin")" > /dev/null
    "$sysmon/parser_win_v2/HTML_Parser/sysmon_parser.exe" "$(w "$out/$name/sysmon.bin")" \
        --outdir "$(w "$out/$name/sysmon")" > "$out/$name/parser.log" 2>&1
    cat "$out/$name/report.txt"
}
for corner in none svs_plus nom turbo max; do
    measure "$corner" "$corner" "$load"
    measure "$corner-hmx" "$corner" "$load" hmx
done
python3 "$root/tests/common/probes/dsp_clock/summarize.py" "$out" | tee "$out/summary.tsv"
