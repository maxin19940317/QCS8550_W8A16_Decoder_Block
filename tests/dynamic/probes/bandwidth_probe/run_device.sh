#!/usr/bin/env bash
# 带宽探针真机运行：每个模式单独起一次进程，同时用 SDK 的 sysMonApp 采 CDSP 的 DDR 读写字节数。
# 需要 root 设备、Hexagon SDK 与 HexKL，不进 run_all.sh。只写设备上本次新建的目录和 /sdcard/sysmon_cdsp.bin。
# 用法：bash tests/dynamic/probes/bandwidth_probe/run_device.sh build/<新目录> <adb transport id>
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
mkdir "$out"

w() { wslpath -w "$1"; }
include=()
for d in "$root/src/dynamic/dsp" "$root/src/common" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" "$sdk/rtos/qurt/computev73/include" \
    "$sdk/rtos/qurt/computev73/include/qurt" "$sdk/rtos/qurt/computev73/include/posix"; do
    include+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fPIC -fno-fast-math -ffp-contract=off -fno-vectorize
    -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror)

build() {  # 名称 是否 HMX
    local name=$1 hmx=$2 objects=() source object only extra=() libs=()
    local sources=("$root/tests/dynamic/probes/bandwidth_probe/probe.c"
        "$root/src/common/linear_hvx.c" "$root/src/dynamic/dsp/"{quantize_amax,quantize_values,scale_output}.c)
    if [[ $hmx ]]; then
        sources+=("$root/src/dynamic/dsp/linear_hmx.c"); extra=(-DDECODER_BLOCK_HMX); libs=("$(w "$lib")")
    fi
    for source in "${sources[@]}"; do
        object=$out/$name-$(basename "$source" .c).o
        only=()
        [[ $(basename "$source") != linear_hmx.c ]] || only=(-mhmx)
        "$tool/hexagon-clang.exe" "${flags[@]}" "${extra[@]}" "${only[@]}" "${include[@]}" -c "$(w "$source")" -o "$(w "$object")"
        objects+=("$(w "$object")")
    done
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
        -o "$(w "$out/lib$name.so")" "${objects[@]}" "${libs[@]}" -lc -lm
}
build bwhvx ""
build bwhmx 1
{
    printf 'source_commit %s\ndsp_flags %s\n' "$(git -C "$root" rev-parse HEAD)" "${flags[*]}"
    sha256sum "$root/tests/dynamic/probes/bandwidth_probe/probe.c" "$root/src/common/linear_hvx.c" "$root/src/dynamic/dsp/"{decoder_block,linear_hmx}.c \
        "$lib" "$out/libbwhvx.so" "$out/libbwhmx.so" "$sysmon/sysMonApp"
} > "$out/identity.txt"

remote=/data/local/tmp/qcs_bandwidth_$$_$(date +%s)
dev() { "$adb" -t "$transport" "$@" < /dev/null; }
dev shell "getprop ro.soc.model; getprop ro.build.fingerprint" | tr -d '\r' > "$out/device.txt"
grep -qx QCS8550 "$out/device.txt"
dev shell "mkdir $remote"
trap 'dev shell "rm -rf $remote"' EXIT
for file in "$runner/android_aarch64/run_main_on_hexagon" "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so" \
    "$sysmon/sysMonApp" "$out/libbwhvx.so" "$out/libbwhmx.so"; do
    dev push "$(w "$file")" "$remote/" > /dev/null
done
dev shell "chmod 755 $remote/run_main_on_hexagon $remote/sysMonApp"

measure() {  # 名称 库 采样秒数 探针参数...
    local name=$1 so=$2 seconds=$3
    shift 3
    mkdir "$out/$name"
    dev shell "cd $remote && rm -f /sdcard/sysmon_cdsp.bin report.txt && \
        { ./sysMonApp profiler --q6 cdsp --duration $seconds > sysmon.log 2>&1 & sleep 2; \
          ADSP_LIBRARY_PATH=$remote timeout 300 ./run_main_on_hexagon 3 $so $remote/report.txt $* > runner.log 2>&1; wait; }"
    dev pull "$remote/report.txt" "$(w "$out/$name/report.txt")" > /dev/null
    dev pull /sdcard/sysmon_cdsp.bin "$(w "$out/$name/sysmon.bin")" > /dev/null
    "$sysmon/parser_win_v2/HTML_Parser/sysmon_parser.exe" "$(w "$out/$name/sysmon.bin")" \
        --outdir "$(w "$out/$name/sysmon")" > "$out/$name/parser.log" 2>&1
    cat "$out/$name/report.txt"
}
for threads in 1 2 4 6; do
    for prefetch in 0 1; do
        measure "read-t$threads-pf$prefetch" libbwhvx.so 14 read $threads $prefetch
    done
done
for backend in hvx hmx; do
    for tokens in 1 8 32; do measure "proj-$backend-t$tokens" libbw$backend.so 20 proj $tokens; done
    measure "block-$backend-decode256" libbw$backend.so 25 decode 256
    measure "block-$backend-decode4000" libbw$backend.so 40 decode 4000
    measure "block-$backend-prefill" libbw$backend.so 25 prefill
done
dev shell "rm -f /sdcard/sysmon_cdsp.bin"
python3 "$root/tests/dynamic/probes/bandwidth_probe/summarize.py" "$out" | tee "$out/summary.tsv"
