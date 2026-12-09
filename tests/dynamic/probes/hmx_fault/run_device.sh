#!/usr/bin/env bash
# HMX 故障注入真机运行（run_main_on_hexagon，unsigned PD），含一个必须失败的反向对照。
# 只写设备上本次新建的目录，结束后删除。需要 Hexagon SDK 与 HexKL，不进 run_all.sh。
# 用法：bash tests/dynamic/probes/hmx_fault/run_device.sh build/<新目录> <adb transport id>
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
for d in "$root/src/dynamic/dsp" "$root/src/common" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" "$sdk/rtos/qurt/computev73/include" \
    "$sdk/rtos/qurt/computev73/include/qurt" "$sdk/rtos/qurt/computev73/include/posix"; do
    include+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fPIC -fno-fast-math -ffp-contract=off -fno-vectorize
    -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror -DDECODER_BLOCK_HMX)
sources=("$root/src/common/linear_hvx.c" "$root/src/dynamic/dsp/"{decoder_block,quantize_amax,quantize_values,scale_output,linear_hmx}.c
    "$root/tests/dynamic/probes/hmx_fault/fault.c")

build() {  # 名称 额外编译参数...
    local name=$1 objects=() source object only
    shift
    for source in "${sources[@]}"; do
        object=$out/$name-$(basename "$source" .c).o
        only=()
        case $(basename "$source") in
            linear_hmx.c) only=(-mhmx -include "$(w "$root/tests/dynamic/probes/hmx_fault/hooks.h")") ;;
            fault.c) only=(-mhmx) ;;
        esac
        "$tool/hexagon-clang.exe" "${flags[@]}" "${only[@]}" "$@" "${include[@]}" -c "$(w "$source")" -o "$(w "$object")"
        objects+=("$(w "$object")")
    done
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
        -o "$(w "$out/lib$name.so")" "${objects[@]}" "$(w "$lib")" -lc -lm
}
build hmxfault
build hmxfaultmut -DHMX_FAULT_MUT
{
    printf 'source_commit %s\ndsp_flags %s\n' "$(git -C "$root" rev-parse HEAD)" "${flags[*]}"
    sha256sum "${sources[@]}" "$root/tests/dynamic/probes/hmx_fault/hooks.h" "$lib" "$out/libhmxfault.so" "$out/libhmxfaultmut.so"
} > "$out/identity.txt"

remote=/data/local/tmp/qcs_hmx_fault_$$_$(date +%s)
dev() { "$adb" -t "$transport" "$@"; }
dev shell "getprop ro.soc.model; getprop ro.build.fingerprint" | tr -d '\r' > "$out/device.txt"
grep -qx QCS8550 "$out/device.txt"
dev shell "mkdir $remote"
trap 'dev shell "rm -rf $remote"' EXIT
dev push "$(w "$runner/android_aarch64/run_main_on_hexagon")" "$remote/" > /dev/null
dev push "$(w "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so")" "$remote/" > /dev/null
for name in hmxfault hmxfaultmut; do
    dev push "$(w "$out/lib$name.so")" "$remote/" > /dev/null
    dev shell "cd $remote && chmod 755 run_main_on_hexagon && ADSP_LIBRARY_PATH=$remote timeout 900 ./run_main_on_hexagon 3 lib$name.so $remote/$name.txt" \
        | tr -d '\r' > "$out/$name-runner.txt" || true
    dev pull "$remote/$name.txt" "$(w "$out/$name.txt")" > /dev/null || { cat "$out/$name-runner.txt"; exit 1; }
done
grep -v '^FAIL' "$out/hmxfault.txt"
grep '^FAIL' "$out/hmxfault.txt" | head -20 || true
grep -q "^HMX_FAULT cases=[0-9]* failed=0$" "$out/hmxfault.txt"
tail -1 "$out/hmxfaultmut.txt"
grep -q "^HMX_FAULT cases=[0-9]* failed=[1-9]" "$out/hmxfaultmut.txt"
echo "HMX_FAULT_DEVICE PASS"
