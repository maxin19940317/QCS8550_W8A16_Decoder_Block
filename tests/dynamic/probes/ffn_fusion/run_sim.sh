#!/usr/bin/env bash
# Isolated v73 simulator experiment for tile-wise gate/up scaling, SwiGLU, row amax and A16.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
qh_hvx=$sdk/libs/qhl_hvx/prebuilt/hexagon_toolv19_v73/libqhmath_hvx.a
qh=$sdk/libs/qhl/prebuilt/hexagon_toolv19_v73/libqhmath.a
qh_header=$sdk/libs/qhl_hvx/inc/qhmath_hvx/qhmath_hvx.h
out=$(realpath -m "${1:?output directory}")
case "$out" in
    "$root"/build/*) ;;
    *) printf 'output directory must be a new directory under %s/build/\n' "$root" >&2; exit 1 ;;
esac
test ! -e "$out" || { printf 'output directory already exists: %s\n' "$out" >&2; exit 1; }

for path in "$tool/hexagon-clang.exe" "$tool/hexagon-sim.exe" "$qh_header" "$qh_hvx" "$qh"; do
    test -f "$path" || { printf 'missing required SDK file: %s\n' "$path" >&2; exit 1; }
done
sha256sum --quiet -c - <<SUMS
1372502c7373173ba5d1e7ed604b35df03011aa5846250c65fc58e0a01d7eb9c  $qh_header
7d2395e46d0f54d2b614296922ad1c6de20d0321b1255a889e97468b3b3525ef  $qh_hvx
528742f61525a7ab62fd60c9af4ea811cf5843ee36a9a4bbc1f1f5b8c3e7a6fb  $qh
SUMS
mkdir "$out"

w() { wslpath -w "$1"; }
winsdk=$(w "$sdk")
includes=()
for d in "$root/src/dynamic/dsp" "$root/src/common" "$sdk/libs/qhl_hvx/inc" "$sdk/incs" \
    "$sdk/incs/stddef" "$sdk/rtos/qurt/computev73/include" \
    "$sdk/rtos/qurt/computev73/include/qurt" "$sdk/rtos/qurt/computev73/include/posix"; do
    includes+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fPIC -fno-fast-math -ffp-contract=off
    -fno-vectorize -fno-slp-vectorize -fstack-usage -std=gnu99 -Wall -Wextra -Werror)

sources=(
    "$root/tests/dynamic/probes/ffn_fusion/probe.c"
    "$root/src/dynamic/dsp/scale_output.c"
    "$root/src/dynamic/dsp/quantize_amax.c"
    "$root/src/dynamic/dsp/quantize_values.c"
)
objects=()
for index in "${!sources[@]}"; do
    object="$out/probe-$index.o"
    "$tool/hexagon-clang.exe" "${flags[@]}" "${includes[@]}" -c \
        "$(w "${sources[$index]}")" -o "$(w "$object")"
    objects+=("$(w "$object")")
done
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared \
    -Wl,-Bsymbolic -Wl,--no-threads -o "$(w "$out/libffn_fusion.so")" \
    "${objects[@]}" "$(w "$qh_hvx")" "$(w "$qh")" -lc -lm

printf '%s\n' \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$winsdk\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"

(cd "$out" && "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval --usefs "$(w "$out")" \
    --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
    "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
    "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
    "--./libffn_fusion.so" > "$out/report.txt" 2>&1)
tr -d '\r' < "$out/report.txt" | grep -E '^(BOUNDARY|EXACT|APPROX|TIME|FFN_FUSION_PROBE)'
tr -d '\r' < "$out/report.txt" | grep -q '^BOUNDARY zero_amax=0 zero_scale=0 nonfinite_rejected=3 cross_tile_max=3.5 PASS$'
tr -d '\r' < "$out/report.txt" | grep -q '^BOUNDARY full_zero_row=PASS$'
tr -d '\r' < "$out/report.txt" | grep -q '^FFN_FUSION_PROBE PASS '

find "$out" -maxdepth 1 -name '*.su' -type f -print -exec cat {} \; > "$out/stack-usage.txt"
{
    printf 'source_commit %s\n' "$(git -C "$root" rev-parse HEAD)"
    printf 'target hexagonv73 simulator; synthetic deterministic INT32 projection sums\n'
    printf 'flags %s\n' "${flags[*]}"
    printf 'compiler_version\n%s\n' "$("$tool/hexagon-clang.exe" --version)"
    sha256sum "${sources[@]}" \
        "$root/tests/dynamic/probes/ffn_fusion/run_sim.sh" \
        "$root/tests/dynamic/probes/ffn_fusion/README.md" \
        "$root/src/dynamic/dsp/swiglu_hvx.h" "$root/src/dynamic/dsp/kernels.h" \
        "$root/src/dynamic/dsp/exact_fp32.h" "$root/src/common/decoder_block.h" \
        "$qh_header" "$qh_hvx" "$qh" "$out/libffn_fusion.so" "$out/report.txt" "$out/stack-usage.txt"
} > "$out/identity.txt"

echo "FFN_FUSION_PROBE_SIM PASS"
