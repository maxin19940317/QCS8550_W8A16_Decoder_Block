#!/usr/bin/env bash
# 固定路线默认构建（不投性能档）在真机上跑 formal 协议，同时用 sysMonApp 采 CDSP 的 Q6 与总线时钟，
# 回答“block 实际运行在什么时钟”。运行器本身不改：sysMon 在另一个 adb 会话里并行采样。
# 需要 root 设备与 Hexagon SDK，不进 run_all.sh。只写设备上 sysMon 用的新目录和 /sdcard/sysmon_cdsp.bin，
# 运行器自己的设备目录由运行器清理。
# 用法：bash tests/common/probes/dsp_clock/run_block.sh build/<新目录> <adb transport id> [build/<已有固定构建>]
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
adb=${ADB:-/mnt/d/platform-tools_r33.0.2-windows/platform-tools/adb.exe}
sysmon=$sdk/tools/utils/sysmon
out=$(realpath -m "${1:?output directory}")
transport=${2:?adb transport id}
mkdir "$out"
w() { wslpath -w "$1"; }
dev() { "$adb" -t "$transport" "$@" < /dev/null; }

build=${3:-}
if [[ -z $build ]]; then
    build=$out/build
    bash "$root/scripts/build.sh" "$build" -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 > "$out/build.log" 2>&1
fi
grep -q '^route qnn_aligned_fixed_a16_v1' "$build/build-identity.txt"

dev shell "getprop ro.soc.model; getprop ro.build.fingerprint" | tr -d '\r' > "$out/device.txt"
grep -qx QCS8550 "$out/device.txt"
remote=/data/local/tmp/qcs_clock_block_$$_$(date +%s)
dev shell "mkdir $remote"
trap 'dev shell "rm -rf $remote /sdcard/sysmon_cdsp.bin"' EXIT
dev push "$(w "$sysmon/sysMonApp")" "$remote/" > /dev/null
dev shell "chmod 755 $remote/sysMonApp; rm -f /sdcard/sysmon_cdsp.bin"
seconds=${CLOCK_BLOCK_SECONDS:-150}
dev shell "cd $remote && ./sysMonApp profiler --q6 cdsp --duration $seconds > sysmon.log 2>&1" &
sampler=$!
sleep 3
python3 "$root/tools/common/run_device.py" --adb "$adb" --transport "$transport" --build "$build" \
    --inputs "$root/build/device-inputs" --fixed-inputs "$root/build/fixed-inputs" --output "$out/run" --mode formal \
    > "$out/run.log" 2>&1 || { tail -20 "$out/run.log"; kill "$sampler" 2>/dev/null || true; exit 1; }
wait "$sampler" || true
dev pull /sdcard/sysmon_cdsp.bin "$(w "$out/sysmon.bin")" > /dev/null
"$sysmon/parser_win_v2/HTML_Parser/sysmon_parser.exe" "$(w "$out/sysmon.bin")" --outdir "$(w "$out/sysmon")" > "$out/parser.log" 2>&1
python3 "$root/tests/common/probes/dsp_clock/summarize_block.py" "$out/sysmon/post_processed_metrics.csv" | tee "$out/summary.txt"
