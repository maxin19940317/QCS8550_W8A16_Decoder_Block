#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/fixed-prefill-hmx-unit.XXXXXX")
fixture=$(mktemp -d "$root/build/fixed-prefill-hmx-fixture.XXXXXX")
rmdir "$fixture"
trap 'rm -rf "$out" "$fixture"' EXIT
trial=${FIXED_T512_TRIAL:-"$root/../QCS8550_Decoder_Quant/build/wt-qnn-q3-batch-kv/build/q3-t512-reset-range-trial"}
OPENBLAS_NUM_THREADS=1 PYTHONPATH="$root/tools/fixed:$root/tools/common" /usr/bin/python3 \
    "$root/tools/fixed/generate_fixed_prefill_fixture.py" \
    "$trial" "$root/build/device-inputs/hidden_short.f32" "$fixture"
sha256sum --quiet -c - <<EOF
ac5f649299a1a2e54e5d8c0964122875d84a918fe69f47bdaeae97ecaa60e044  $fixture/swiglu_gate.u16
98d69ab046bd60f613a30c6d0ad31649ffbca8841967008d56d9428a00d0a1b9  $fixture/swiglu_up.u16
31cc3b53f1074d59505430556948575b1e78a97d95b88d473135c08ba451b227  $fixture/swiglu_product.u16
EOF

gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L -DFIXED_PREFILL_HMX_FAKE \
    -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_HMX_PLAN_TEST \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_hmx.c" -lm -o "$out/test"
"$out/test" "$fixture"

gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE \
    -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED \
    -DDECODER_BLOCK_FIXED_T512_PROJ_DIRECT -DFIXED_PREFILL_HMX_FAKE \
    -DFIXED_PREFILL_HMX_PROBE_CROP \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_hmx.c" -lm -o "$out/proj-direct"
"$out/proj-direct" "$fixture"

gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_hmx.c" -lm -o "$out/av-block-lut"
"$out/av-block-lut" "$fixture"

gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT \
    -DDECODER_BLOCK_FIXED_T512_AV_LUT_WIDE \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_hmx.c" -lm -o "$out/av-block-lut-wide"
"$out/av-block-lut-wide" "$fixture"

gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE \
    -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED \
    -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32 -DFIXED_PREFILL_HMX_FAKE \
    -DFIXED_PREFILL_HMX_PLAN_TEST \
    -DFIXED_PREFILL_HMX_PROBE_CROP \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_hmx.c" -lm -o "$out/proj-blocks32"
"$out/proj-blocks32" "$fixture"

gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L -DFIXED_PREFILL_HMX_FAKE \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_hmx.c" -lm -o "$out/real-shapes"
"$out/real-shapes" shape-only

gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L -DFIXED_PREFILL_HMX_FAKE \
    -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_HMX_SWAP_PLANES \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_hmx.c" -lm -o "$out/swap-planes"
if "$out/swap-planes" "$fixture" >"$out/swap-planes.txt" 2>&1; then
    echo "fixed prefill HMX high/low-plane mutation survived" >&2
    exit 1
fi
echo "fixed prefill HMX mutations: PASS (1 caught)"

sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
w() { wslpath -w "$1"; }
includes=()
for directory in "$root/src/fixed/dsp" "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do
    includes+=("-I$(w "$directory")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 \
       -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)
"$tool/hexagon-clang.exe" "${flags[@]}" "${includes[@]}" \
    -c "$(w "$root/src/fixed/dsp/fixed_prefill_hmx.c")" -o "$(w "$out/fixed_prefill_hmx.o")"
"$tool/hexagon-clang.exe" "${flags[@]}" "${includes[@]}" \
    -c "$(w "$root/src/fixed/dsp/fixed_prefill_kernels.c")" -o "$(w "$out/fixed_prefill_kernels.o")"
direct_flags=("${flags[@]}" -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE \
              -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED \
              -DDECODER_BLOCK_FIXED_T512_PROJ_DIRECT)
"$tool/hexagon-clang.exe" "${direct_flags[@]}" "${includes[@]}" \
    -c "$(w "$root/src/fixed/dsp/fixed_prefill_hmx.c")" -o "$(w "$out/fixed_prefill_hmx-direct.o")"
"$tool/hexagon-clang.exe" "${direct_flags[@]}" "${includes[@]}" \
    -c "$(w "$root/src/fixed/dsp/fixed_prefill_kernels.c")" -o "$(w "$out/fixed_prefill_kernels-direct.o")"
echo "fixed prefill Hexagon compile: PASS"

winsdk=$(w "$sdk")
sim_flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -fPIC -O2 -std=gnu99 \
           -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
           -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP)
sim_objects=()
for source in "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
              "$root/src/fixed/dsp/fixed_kernels.c" \
              "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
              "$root/tests/fixed/unit/test_fixed_prefill_hmx.c"; do
    object=$out/sim-$(basename "$source" .c).o
    "$tool/hexagon-clang.exe" "${sim_flags[@]}" "${includes[@]}" \
        -c "$(w "$source")" -o "$(w "$object")"
    sim_objects+=("$(w "$object")")
done
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared \
    -Wl,-Bsymbolic -Wl,--no-threads -o "$(w "$out/libfixed-prefill-hmx-unit.so")" \
    "${sim_objects[@]}" -lc -lm
printf '%s\n' \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$winsdk\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
(cd "$out" && timeout 300 "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval \
    --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 \
    --rtos "$(w "$out/osam.cfg")" \
    "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
    "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
    --./libfixed-prefill-hmx-unit.so "$(w "$fixture")" > sim-report.txt 2>&1)
tr -d '\r' < "$out/sim-report.txt" | grep -q '^FIXED_PREFILL_HMX_UNIT PASS$'
echo "fixed prefill HVX simulator unit: PASS"

real_flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 \
            -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
            -DFIXED_PREFILL_HMX_PROBE_CROP)
lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
run_real_hmx() {
    local name=$1 mutation=${2:-} objects=()
    for source in "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
                  "$root/tests/fixed/unit/test_fixed_prefill_hmx_real.c"; do
        local object=$out/$name-$(basename "$source" .c).o
        "$tool/hexagon-clang.exe" "${real_flags[@]}" $mutation "${includes[@]}" \
            -c "$(w "$source")" -o "$(w "$object")"
        objects+=("$(w "$object")")
    done
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared \
        -Wl,-Bsymbolic -Wl,--no-threads -o "$(w "$out/lib$name.so")" \
        "${objects[@]}" "$(w "$lib")" -lc -lm
    (cd "$out" && timeout 300 "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval \
        --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 \
        --rtos "$(w "$out/osam.cfg")" \
        "$winsdk\rtos\qurt\computev73\sdksim_bin\runelf.pbn" -- \
        "$winsdk\libs\run_main_on_hexagon\ship\hexagon_toolv19_v73\run_main_on_hexagon_sim" \
        --./lib$name.so > "$name.txt" 2>&1) || true
}
run_real_hmx real-hmx
tr -d '\r' < "$out/real-hmx.txt" | grep -q '^FIXED_PREFILL_HMX_REAL PASS$'
run_real_hmx real-hmx-blocks32 '-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32 -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED'
tr -d '\r' < "$out/real-hmx-blocks32.txt" | grep -q '^FIXED_PREFILL_HMX_REAL PASS$'
run_real_hmx real-hmx-blocks32-group4 '-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32 -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED -DDECODER_BLOCK_FIXED_T512_FFN_GROUP=4'
tr -d '\r' < "$out/real-hmx-blocks32-group4.txt" | grep -q '^FIXED_PREFILL_HMX_REAL PASS$'
run_real_hmx real-hmx-mutation -DFIXED_PREFILL_HMX_SWAP_PLANES
if tr -d '\r' < "$out/real-hmx-mutation.txt" | grep -q '^FIXED_PREFILL_HMX_REAL PASS$'; then
    echo "real HMX high/low-plane mutation survived" >&2
    exit 1
fi
grep -q 'CHECK failed' "$out/real-hmx-mutation.txt"
echo "fixed prefill real HMX simulator: PASS (plane mutation caught)"
