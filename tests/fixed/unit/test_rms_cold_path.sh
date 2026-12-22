#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(mktemp -d "$root/build/rms-cold-path.XXXXXX")
echo "RMS cold-path evidence: $out"
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
w() { wslpath -w "$1"; }
includes=()
for d in "$root/src/common" "$root/src/fixed/dsp" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do includes+=("-I$(w "$d")"); done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fPIC -std=gnu99 -fno-fast-math -ffp-contract=off
       -fno-vectorize -fno-slp-vectorize -Wall -Wextra -Werror -ffunction-sections -fdata-sections
       -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
       -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER
       -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED -DDECODER_BLOCK_FIXED_T512_RMS_HVX
       -DDECODER_BLOCK_FIXED_T512_RMS_HVX_SUM -DDECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD
       -DDECODER_BLOCK_FIXED_T512_RMS_OPT -DFIXED_PREFILL_SOFTMAX -DFIXED_PREFILL_FAKE_PIPELINE)
printf '%s\n' "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$(w "$sdk")\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
run() {
    local name=$1
    (cd "$out" && timeout 300 "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval --usefs "$(w "$out")" \
        --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
        "$(w "$sdk/rtos/qurt/computev73/sdksim_bin/runelf.pbn")" -- \
        "$(w "$sdk/libs/run_main_on_hexagon/ship/hexagon_toolv19_v73/run_main_on_hexagon_sim")" \
        --./"$name.so" > "$name.log" 2>&1)
}
compile() {
    local name=$1 test=$2 include_prefill=$3
    shift 3
    local sources=("$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c"
                   "$root/src/fixed/dsp/fixed_prefill_softmax.c" "$root/tests/fixed/unit/$test") objects=()
    if [[ $include_prefill == 1 ]]; then sources+=("$root/src/fixed/dsp/fixed_prefill.c"); fi
    for source in "${sources[@]}"; do
        local object=$out/$name-$(basename "$source" .c).o
        "$tool/hexagon-clang.exe" "${flags[@]}" "${variant[@]}" "$@" "${includes[@]}" -c "$(w "$source")" -o "$(w "$object")"
        objects+=("$(w "$object")")
    done
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
        -Wl,--gc-sections -o "$(w "$out/$name.so")" "${objects[@]}" -lc -lm
}
for mode in control split mask; do
    variant=()
    if [[ $mode != control ]]; then variant+=(-DDECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK); fi
    if [[ $mode == mask ]]; then variant+=(-DDECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK); fi
    compile "$mode-map" test_rms_cold_path.c 0
    run "$mode-map"
    tr -d '\r' < "$out/$mode-map.log" | grep '^RMS_COLD_PATH PASS'
    for centered in 0 1; do
        cflag=(); if [[ $centered == 1 ]]; then cflag=(-DDECODER_BLOCK_FIXED_T512_RMS_CENTERED); fi
        compile "$mode-counts-$centered" test_rms_cold_counts.c 0 "${cflag[@]}" -DDECODER_BLOCK_PROFILE -DDECODER_BLOCK_FIXED_T512_RMS_PROFILE
        run "$mode-counts-$centered"
        tr -d '\r' < "$out/$mode-counts-$centered.log" | grep '^RMS_COLD_COUNTS PASS'
        compile "$mode-rms-$centered" test_rms_hvx_guard.c 1 "${cflag[@]}"
        run "$mode-rms-$centered"
        tr -d '\r' < "$out/$mode-rms-$centered.log" | grep '^RMS_HVX_GUARD_AND_ADD_UNIT PASS'
        compile "$mode-domain-$centered" test_fixed_rms_domain.c 0 "${cflag[@]}"
        run "$mode-domain-$centered"
        tr -d '\r' < "$out/$mode-domain-$centered.log" | grep '^RMS_DOMAIN_UNIT PASS'
    done
    if [[ $mode != control ]]; then
        compile "$mode-mutation" test_rms_hvx_guard.c 1 -DDECODER_BLOCK_FIXED_T512_RMS_CENTERED -DFIXED_PREFILL_MUTATION_RMS_NEW_ROOT_FALLBACK
        run "$mode-mutation" || true
        tr -d '\r' < "$out/$mode-mutation.log" | grep 'RMS mismatch'
        if grep -q '^RMS_HVX_GUARD_AND_ADD_UNIT PASS' "$out/$mode-mutation.log"; then exit 1; fi
    fi
done
echo 'RMS_COLD_PATH V73 mapping + numeric + mutation: PASS'
