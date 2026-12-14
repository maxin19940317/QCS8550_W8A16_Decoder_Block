#!/usr/bin/env bash
# Real v73 HMX gate/up projection plus output-tile FFN fusion; simulator only.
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
out=$(realpath -m "${1:?output directory}")
case "$out" in
    "$root"/build/*) ;;
    *) printf 'output directory must be a new directory under %s/build/\n' "$root" >&2; exit 1 ;;
esac
test ! -e "$out" || { printf 'output directory already exists: %s\n' "$out" >&2; exit 1; }

for path in "$tool/hexagon-clang.exe" "$tool/hexagon-sim.exe" "$hexkl_header" "$hexkl_lib" \
    "$qh_hvx_header" "$qh_hvx" "$qh"; do
    test -f "$path" || { printf 'missing required SDK file: %s\n' "$path" >&2; exit 1; }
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
winsdk=$(w "$sdk")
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

printf '%s\n' \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$winsdk\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"

(cd "$out" && "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval --usefs "$(w "$out")" \
    --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
    "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
    "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
    "--./libhmx_ffn_probe.so" "probe-report.txt" > "$out/simulator.log" 2>&1) || true
test -s "$out/probe-report.txt" || { tail -20 "$out/simulator.log"; exit 1; }
mv "$out/probe-report.txt" "$out/report.txt"
tr -d '\r' < "$out/report.txt" | grep -E '^(HMX_SETUP|DOT_CHECK|COMPARE|TIME|HMX_FFN_PROBE)'
tr -d '\r' < "$out/report.txt" | grep -q '^DOT_CHECK samples=30 exact=1$'
tr -d '\r' < "$out/report.txt" | grep -q '^COMPARE output_bitwise_mismatches=0 a16_mismatches=0 amax_mismatches=0 scale_mismatches=0 nonfinite=0 '
tr -d '\r' < "$out/report.txt" | grep -q '^QHMATH_COMPARE .*nonfinite=0 .*gate=2e-6/2e-5$'
tr -d '\r' < "$out/report.txt" | grep -q '^HMX_FFN_PROBE status=PASS setup=0 unlock=0 real_hmx=1 production_shape=64x4864x896 generated_amax=1$'
tr -d '\r' < "$out/report.txt" | grep -q '^TIME arm=staged_full_projection .*warmup=1 reps=3 '
tr -d '\r' < "$out/report.txt" | grep -q '^TIME arm=alternating_tile_exact .*warmup=1 reps=3 '
tr -d '\r' < "$out/report.txt" | grep -q '^TIME arm=alternating_tile_qhmath_4worker .*warmup=1 reps=3 '
tr -d '\r' < "$out/report.txt" | grep -q '^TIMING_SCOPE hmx_projection_thread=1 swiglu_workers=4 swiglu=qhmath_hvx_exp_af quantize=exact_hvx production_dispatch=0 complete_decoder_block=0$'

find "$out" -maxdepth 1 -name '*.su' -type f -print -exec cat {} \; > "$out/stack-usage.txt"
{
    printf 'source_commit %s\n' "$(git -C "$root" rev-parse HEAD)"
    printf 'target hexagonv73 QuRT simulator; real HexKL HMX; deterministic local test weights/activations\n'
    printf 'flags %s\n' "${flags[*]}"
    printf 'compiler_version\n%s\n' "$("$tool/hexagon-clang.exe" --version)"
    sha256sum "${sources[@]}" "$root/tests/dynamic/probes/ffn_fusion/run_hmx_sim.sh" \
        "$root/src/dynamic/dsp/linear_hmx.c" "$root/src/dynamic/dsp/linear_hmx.h" \
        "$root/src/dynamic/dsp/scale_output.c" "$root/src/dynamic/dsp/quantize_amax.c" \
        "$root/src/dynamic/dsp/quantize_values.c" "$root/src/dynamic/dsp/exact_fp32.h" \
        "$hexkl_header" "$hexkl_lib" "$root/src/dynamic/dsp/swiglu_hvx.h" \
        "$qh_hvx_header" "$qh_hvx" "$qh" "$out/libhmx_ffn_probe.so" \
        "$out/report.txt" "$out/simulator.log" "$out/stack-usage.txt"
} > "$out/identity.txt"

echo "HMX_FFN_PROBE_SIM PASS"
