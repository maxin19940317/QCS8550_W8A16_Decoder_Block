#!/usr/bin/env bash
# Real v73 HMX gate/up tile-fusion probe on an explicitly selected device.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
hexkl_header=$hexkl/include/hexkl_micro.h
hexkl_lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
qh_hvx_header=$sdk/libs/qhl_hvx/inc/qhmath_hvx/qhmath_hvx.h
qh_hvx=$sdk/libs/qhl_hvx/prebuilt/hexagon_toolv19_v73/libqhmath_hvx.a
qh=$sdk/libs/qhl/prebuilt/hexagon_toolv19_v73/libqhmath.a
runner=$sdk/libs/run_main_on_hexagon/ship
adb=${ADB:-/mnt/d/platform-tools_r33.0.2-windows/platform-tools/adb.exe}
acceptance=$root/contracts/dynamic/acceptance.json
tar_bin=/usr/bin/tar
out=$(realpath -m "${1:?output directory}")
transport=${2:?explicit adb transport id required}
[[ "$out" == "$root"/build/* && "$transport" =~ ^[1-9][0-9]*$ ]] || {
    printf 'usage: %s build/<new-directory> <numeric adb transport id>\n' "$0" >&2
    exit 2
}
test ! -e "$out" || { printf 'output directory already exists: %s\n' "$out" >&2; exit 1; }
for path in "$tool/hexagon-clang.exe" "$tool/hexagon-llvm-objdump.exe" \
    "$hexkl_header" "$hexkl_lib" "$qh_hvx_header" "$qh_hvx" "$qh" \
    "$runner/android_aarch64/run_main_on_hexagon" \
    "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so" "$adb" "$acceptance" \
    "$root/tests/dynamic/probes/ffn_fusion/verify_device_identity.py" "$tar_bin"; do
    test -f "$path" || { printf 'missing required file: %s\n' "$path" >&2; exit 1; }
done
sha256sum --quiet -c - <<SUMS
ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c  $hexkl_header
e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262  $hexkl_lib
1372502c7373173ba5d1e7ed604b35df03011aa5846250c65fc58e0a01d7eb9c  $qh_hvx_header
7d2395e46d0f54d2b614296922ad1c6de20d0321b1255a889e97468b3b3525ef  $qh_hvx
528742f61525a7ab62fd60c9af4ea811cf5843ee36a9a4bbc1f1f5b8c3e7a6fb  $qh
SUMS
mkdir "$out"

w() { wslpath -w "$1"; }
includes=()
for d in "$root/src/dynamic/dsp" "$root/src/common" "$hexkl/include" "$sdk/libs/qhl_hvx/inc" "$sdk/incs" \
    "$sdk/incs/stddef" "$sdk/rtos/qurt/computev73/include" \
    "$sdk/rtos/qurt/computev73/include/qurt" "$sdk/rtos/qurt/computev73/include/posix"; do
    includes+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -O2 -fPIC -fno-fast-math
    -ffp-contract=off -fstack-usage -std=gnu99 -Wall -Wextra -Werror)
sources=(
    "$root/tests/dynamic/probes/ffn_fusion/hmx_ffn_probe.c"
    "$root/src/dynamic/dsp/scale_output.c"
    "$root/src/dynamic/dsp/quantize_amax.c"
    "$root/src/dynamic/dsp/quantize_values.c"
)
objects=()
for index in "${!sources[@]}"; do
    object="$out/hmx-ffn-$index.o"
    "$tool/hexagon-clang.exe" "${flags[@]}" "${includes[@]}" -c \
        "$(w "${sources[$index]}")" -o "$(w "$object")"
    objects+=("$(w "$object")")
done
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -mhmx -fPIC -shared \
    -Wl,-Bsymbolic -Wl,--no-threads -o "$(w "$out/libhmx_ffn_probe.so")" \
    "${objects[@]}" "$(w "$hexkl_lib")" "$(w "$qh_hvx")" "$(w "$qh")" -lc -lm
"$tool/hexagon-llvm-objdump.exe" -d "$(w "$out/libhmx_ffn_probe.so")" > "$out/disassembly.txt"

dev() { "$adb" -t "$transport" "$@" < /dev/null; }
device_serial=$(dev get-serialno | tr -d '\r')
test -n "$device_serial"
printf '%s' "$device_serial" | sha256sum | cut -d' ' -f1 > "$out/serial.sha256"
dev shell 'getprop ro.soc.model; getprop ro.product.device; getprop ro.build.fingerprint; uname -m' \
    | tr -d '\r' > "$out/device.txt"
python3 "$root/tests/dynamic/probes/ffn_fusion/verify_device_identity.py" \
    "$acceptance" "$out/device.txt" "$out/serial.sha256"

{
    printf 'source_commit %s\n' "$(git -C "$root" rev-parse HEAD)"
    printf 'transport %s\n' "$transport"
    printf 'target hexagonv73; real HexKL HMX; generated deterministic probe weights and activations; no model inputs\n'
    printf 'flags %s\n' "${flags[*]}"
    printf 'timing_scope one_hmx_projection_thread four_qhmath_workers exact_hvx_quantize; no production dispatch or complete block\n'
    printf 'compiler_version\n%s\n' "$("$tool/hexagon-clang.exe" --version)"
    sha256sum "$out/device.txt" "$out/serial.sha256"
    sha256sum "$tool/hexagon-clang.exe" "$tool/hexagon-llvm-objdump.exe" \
        "$acceptance" "$root/tests/dynamic/probes/ffn_fusion/README.md"
    sha256sum "${sources[@]}" "$root/tests/dynamic/probes/ffn_fusion/run_hmx_device.sh" \
        "$root/tests/dynamic/probes/ffn_fusion/verify_device_identity.py" \
        "$tar_bin" \
        "$root/src/dynamic/dsp/linear_hmx.c" "$root/src/dynamic/dsp/linear_hmx.h" \
        "$root/src/dynamic/dsp/scale_output.c" "$root/src/dynamic/dsp/quantize_amax.c" \
        "$root/src/dynamic/dsp/quantize_values.c" "$root/src/dynamic/dsp/exact_fp32.h" \
        "$root/src/dynamic/dsp/swiglu_hvx.h" "$qh_hvx_header" "$qh_hvx" "$qh" \
        "$hexkl_header" "$hexkl_lib" "$runner/android_aarch64/run_main_on_hexagon" \
        "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so" \
        "$out/libhmx_ffn_probe.so" "$out/disassembly.txt"
} > "$out/identity.txt"

remote=/data/local/tmp/qcs_ffn_hmx_${transport}_$(date +%Y%m%d%H%M%S)_$$
printf '%s\n' "$remote" > "$out/device-path.txt"
dev shell "mkdir $remote"
cleanup_remote() {
    dev shell "rm -rf $remote" >/dev/null 2>&1 || true
}
trap cleanup_remote EXIT
for pair in "$runner/android_aarch64/run_main_on_hexagon:run_main_on_hexagon" \
    "$runner/hexagon_toolv19_v73/librun_main_on_hexagon_skel.so:librun_main_on_hexagon_skel.so" \
    "$out/libhmx_ffn_probe.so:libhmx_ffn_probe.so"; do
    file=${pair%:*}
    name=${pair##*:}
    dev push "$(w "$file")" "$remote/$name" > "$out/push-$name.txt" 2>&1
    local_hash=$(sha256sum "$file" | cut -d' ' -f1)
    remote_hash=$(dev shell "sha256sum $remote/$name" | tr -d '\r' | cut -d' ' -f1)
    [[ "$local_hash" == "$remote_hash" ]] || {
        printf 'remote hash mismatch for %s\n' "$name" >&2
        exit 1
    }
done
dev shell "chmod 755 $remote/run_main_on_hexagon; cd $remote && LD_LIBRARY_PATH=/vendor/lib64 ADSP_LIBRARY_PATH=$remote timeout 900 ./run_main_on_hexagon 3 libhmx_ffn_probe.so $remote/report.txt; echo DECODER_BLOCK_RC=\$?" \
    > "$out/runner.txt" 2>&1
grep -q '^DECODER_BLOCK_RC=0' "$out/runner.txt"
dev pull "$remote/report.txt" "$(w "$out/report.txt")" > "$out/pull.txt" 2>&1
grep -q '^DOT_CHECK samples=30 exact=1$' "$out/report.txt"
grep -q '^COMPARE output_bitwise_mismatches=0 a16_mismatches=0 amax_mismatches=0 scale_mismatches=0 nonfinite=0 ' "$out/report.txt"
grep -q '^QHMATH_COMPARE .*nonfinite=0 .*gate=2e-6/2e-5$' "$out/report.txt"
grep -q '^HMX_FFN_PROBE status=PASS setup=0 unlock=0 real_hmx=1 production_shape=64x4864x896 generated_amax=1$' "$out/report.txt"
grep -q '^TIME arm=staged_full_projection .*warmup=1 reps=3 ' "$out/report.txt"
grep -q '^TIME arm=alternating_tile_exact .*warmup=1 reps=3 ' "$out/report.txt"
grep -q '^TIME arm=alternating_tile_qhmath_4worker .*warmup=1 reps=3 ' "$out/report.txt"
grep -q '^TIMING_SCOPE hmx_projection_thread=1 swiglu_workers=4 swiglu=qhmath_hvx_exp_af quantize=exact_hvx production_dispatch=0 complete_decoder_block=0$' "$out/report.txt"
cat "$out/report.txt"

find "$out" -maxdepth 1 -name '*.su' -type f -print -exec cat {} \; > "$out/stack-usage.txt"
sha256sum "$out/device.txt" "$out/serial.sha256" "$out/identity.txt" "$out/report.txt" \
    "$out/runner.txt" "$out/pull.txt" "$out/stack-usage.txt" "$out/disassembly.txt" \
    "$out/device-path.txt" > "$out/outputs.sha256"
"$tar_bin" -czf "$out/ffn-hmx-device-bundle.tar.gz" -C "$out" \
    device.txt serial.sha256 identity.txt report.txt runner.txt pull.txt stack-usage.txt \
    disassembly.txt device-path.txt outputs.sha256
sha256sum "$out/ffn-hmx-device-bundle.tar.gz" > "$out/ffn-hmx-device-bundle.tar.gz.sha256"
echo "HMX_FFN_PROBE_DEVICE PASS"
