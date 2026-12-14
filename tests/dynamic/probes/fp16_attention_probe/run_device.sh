#!/usr/bin/env bash
# Build and run the isolated FP16 attention HMX probe on the registered QCS8550 device.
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
for d in "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" "$sdk/rtos/qurt/computev73/include" \
    "$sdk/rtos/qurt/computev73/include/qurt" "$sdk/rtos/qurt/computev73/include/posix"; do
    include+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 -ffp-contract=off -fno-fast-math
    -Wall -Wextra -Werror)
source=$root/tests/dynamic/probes/fp16_attention_probe/probe.c
"$tool/hexagon-clang.exe" "${flags[@]}" "${include[@]}" -c "$(w "$source")" -o "$(w "$out/probe.o")"
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
    -o "$(w "$out/libfp16attnprobe.so")" "$(w "$out/probe.o")" "$(w "$lib")" -lm -lc
"$tool/hexagon-llvm-objdump.exe" -d "$(w "$out/libfp16attnprobe.so")" > "$out/disassembly.txt"
{
    printf 'source_commit %s\ndsp_flags %s\n' "$(git -C "$root" rev-parse HEAD)" "${flags[*]}"
    sha256sum "$source" "$root/tools/dynamic/analyze_fp16_attention_probe.py" "$hexkl/include/hexkl_micro.h" "$lib" \
        "$out/libfp16attnprobe.so"
} > "$out/identity.txt"

remote=/data/local/tmp/qcs_fp16_attn_probe_$$_$(date +%s)
dev() { "$adb" -t "$transport" "$@"; }
dev shell 'getprop ro.soc.model; getprop ro.build.fingerprint' | tr -d '\r' > "$out/device.txt"
grep -qx QCS8550 "$out/device.txt"
dev shell "mkdir $remote"
trap 'dev shell "rm -rf $remote"' EXIT
dev push "$(w "$runner/android_aarch64/run_main_on_hexagon")" "$remote/" > /dev/null
dev push "$(w "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so")" "$remote/" > /dev/null
dev push "$(w "$out/libfp16attnprobe.so")" "$remote/" > /dev/null
dev shell "cd $remote && chmod 755 run_main_on_hexagon && ADSP_LIBRARY_PATH=$remote timeout 300 ./run_main_on_hexagon 3 libfp16attnprobe.so $remote/report.txt" \
    | tr -d '\r' > "$out/runner.txt" || true
dev pull "$remote/report.txt" "$(w "$out/report.txt")" > /dev/null || { cat "$out/runner.txt"; exit 1; }
cat "$out/report.txt"
grep -q '^FP16_ATTN_PROBE cases=6 failed=0 setup=0 unlock=0' "$out/report.txt"
python3 "$root/tools/dynamic/analyze_fp16_attention_probe.py" "$out/report.txt" --json | tee "$out/analysis.json"
echo 'FP16_ATTN_PROBE_DEVICE PASS'
