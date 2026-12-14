#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(realpath -m "${1:?new simulator output directory required}")
[[ "$out" == "$root"/build/* ]]
test ! -e "$out" || { printf 'output already exists: %s\n' "$out" >&2; exit 1; }
mkdir "$out"
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
hexkl_lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
qh_hvx=$sdk/libs/qhl_hvx/prebuilt/hexagon_toolv19_v73/libqhmath_hvx.a
qh=$sdk/libs/qhl/prebuilt/hexagon_toolv19_v73/libqhmath.a
for file in "$tool/hexagon-clang.exe" "$tool/hexagon-sim.exe" \
    "$hexkl/include/hexkl_micro.h" "$hexkl_lib" "$qh_hvx" "$qh"; do
    test -f "$file" || { printf 'missing required file: %s\n' "$file" >&2; exit 1; }
done
sha256sum --quiet -c - <<SUMS
ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c  $hexkl/include/hexkl_micro.h
e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262  $hexkl_lib
1372502c7373173ba5d1e7ed604b35df03011aa5846250c65fc58e0a01d7eb9c  $sdk/libs/qhl_hvx/inc/qhmath_hvx/qhmath_hvx.h
7d2395e46d0f54d2b614296922ad1c6de20d0321b1255a889e97468b3b3525ef  $qh_hvx
528742f61525a7ab62fd60c9af4ea811cf5843ee36a9a4bbc1f1f5b8c3e7a6fb  $qh
SUMS
w() { wslpath -w "$1"; }
winsdk=$(w "$sdk")
includes=()
for dir in "$root/src/dynamic/dsp" "$root/src/common" "$hexkl/include" "$sdk/libs/qhl_hvx/inc" \
    "$sdk/incs" "$sdk/incs/stddef" "$sdk/rtos/qurt/computev73/include" \
    "$sdk/rtos/qurt/computev73/include/qurt" "$sdk/rtos/qurt/computev73/include/posix"; do
    includes+=("-I$(w "$dir")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -O2 -fPIC -fno-fast-math
    -ffp-contract=off -fstack-usage -std=gnu99 -Wall -Wextra -Werror
    -DDECODER_BLOCK_PREFILL_BLOCK=32 -DDECODER_BLOCK_T512_PREFILL_64 -DDECODER_BLOCK_T512_ATTN_BATCH=3
    -DDECODER_BLOCK_T512_PROJ_OPT=2 -DDECODER_BLOCK_T512_PREP
    -DDECODER_BLOCK_QNT_EXACT -DDECODER_BLOCK_TAIL_EXACT -DDECODER_BLOCK_RES_EXACT
    -DDECODER_BLOCK_T512_SOFTMAX_HVX -DDECODER_BLOCK_T512_SWIGLU_HVX
    -DDECODER_BLOCK_T512_SWIGLU_RECIP -DDECODER_BLOCK_T512_QK16_HMX
    -DDECODER_BLOCK_FFN_HMX_TILE_FUSION)
sources=(
    "$root/tests/dynamic/unit/test_ffn_tile_fusion_sim.c"
    "$root/src/dynamic/dsp/linear_hmx.c"
    "$root/src/common/linear_hvx.c"
    "$root/src/dynamic/dsp/scale_output.c"
    "$root/src/dynamic/dsp/quantize_amax.c"
    "$root/src/dynamic/dsp/quantize_values.c"
)
objects=()
for i in "${!sources[@]}"; do
    obj="$out/ffn-fusion-$i.o"
    only=()
    [[ ${sources[$i]} != */linear_hmx.c ]] || only=(-mhmx "-I$(w "$hexkl/include")")
    "$tool/hexagon-clang.exe" "${flags[@]}" "${only[@]}" "${includes[@]}" \
        -c "$(w "${sources[$i]}")" -o "$(w "$obj")"
    objects+=("$(w "$obj")")
done
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -mhmx -fPIC -shared \
    -Wl,-Bsymbolic -Wl,--no-threads -o "$(w "$out/libffn_tile_fusion_test.so")" \
    "${objects[@]}" "$(w "$hexkl_lib")" "$(w "$qh_hvx")" "$(w "$qh")" -lc -lm
printf '%s\n' \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$winsdk\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
(cd "$out" && "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval --usefs "$(w "$out")" \
    --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
    "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
    "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
    "--./libffn_tile_fusion_test.so" > "$out/simulator.log" 2>&1) || true
grep -q '^FFN_TILE_FUSION_SIM status=PASS ' "$out/simulator.log" || {
    tail -30 "$out/simulator.log"
    exit 1
}
grep '^FFN_TILE_FUSION_SIM' "$out/simulator.log"
find "$out" -maxdepth 1 -name '*.su' -type f -print -exec cat {} \; > "$out/stack-usage.txt"
{
    printf 'source_commit %s\n' "$(git -C "$root" rev-parse HEAD)"
    printf 'scope Hexagon v73 simulator; synthetic weights/activation; historical T512 QK16 flags; production HMX tile API and FFN worker helper\n'
    printf 'flags %s\n' "${flags[*]}"
    sha256sum "${sources[@]}" "$root/src/dynamic/dsp/linear_hmx.h" \
        "$root/src/dynamic/dsp/ffn_parallel.h" "$root/src/dynamic/dsp/worker_pool.h" \
        "$root/src/dynamic/dsp/swiglu_hvx.h" "$root/src/dynamic/dsp/kernels.h" \
        "$root/tests/dynamic/unit/test_ffn_tile_fusion_sim.sh" "$out/libffn_tile_fusion_test.so" \
        "$out/simulator.log" "$out/stack-usage.txt"
} > "$out/identity.txt"
echo "FFN_TILE_FUSION_SIM PASS"
