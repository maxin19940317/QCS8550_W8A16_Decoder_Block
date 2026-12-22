#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(mktemp -d "$root/build/fixed-prefill-softmax-opt.XXXXXX")
trap 'rm -rf "$out"' EXIT

flags=(-DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_AV_PANEL -DDECODER_BLOCK_FIXED_T512_SOFTMAX_OPT
       -DDECODER_BLOCK_FIXED_T512_AV_PREFIX -DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
       -DDECODER_BLOCK_FIXED_T512_AV_ZP0 -DFIXED_PREFILL_HMX_FAKE
       -DFIXED_PREFILL_HMX_PROBE_CROP)
sources=("$root/src/fixed/dsp/fixed_prefill_softmax.c"
         "$root/src/fixed/dsp/fixed_prefill_hmx.c"
         "$root/tests/fixed/unit/test_fixed_prefill_softmax_opt.c")
gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L -ffp-contract=off -fno-fast-math \
    "${flags[@]}" -ffunction-sections -fdata-sections -I"$root/src/fixed/dsp" \
    "${sources[@]}" -Wl,--gc-sections -lm -o "$out/test-host"
"$out/test-host"

sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
w() { wslpath -w "$1"; }
includes=()
for directory in "$root/src/fixed/dsp" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do
    includes+=("-I$(w "$directory")")
done
target_flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -fPIC -O2 -std=gnu99
              -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror "${flags[@]}")
compile_target() {
    local name=$1 mutation=${2:-} objects=()
    for source in "${sources[@]}"; do
        local object=$out/$name-$(basename "$source" .c).o
        "$tool/hexagon-clang.exe" "${target_flags[@]}" $mutation "${includes[@]}" \
            -c "$(w "$source")" -o "$(w "$object")"
        objects+=("$(w "$object")")
    done
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared \
        -Wl,-Bsymbolic -Wl,--no-threads -o "$(w "$out/$name.so")" \
        "${objects[@]}" -lc -lm
}
run_target() {
    local name=$1 tag=$1
    shift
    if [[ $# -gt 0 ]]; then tag=$tag-$1; fi
    if ! (cd "$out" && timeout 300 "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval \
        --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 \
        --rtos "$(w "$out/osam.cfg")" \
        "$(w "$sdk")\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
        "$(w "$sdk")\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
        --./$name.so "$@" > "$tag.log" 2>&1); then
        tr -d '\r' < "$out/$tag.log" >&2
        return 1
    fi
}
printf '%s\n' \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$(w "$sdk")\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
compile_target softmax-opt
pids=()
for tile in 0 1 2 3 4 5 6 7; do
    run_target softmax-opt "$tile" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "$pid"
done
for tile in 0 1 2 3 4 5 6 7; do
    tr -d '\r' < "$out/softmax-opt-$tile.log" | grep -q '^FIXED_PREFILL_SOFTMAX_OPT_UNIT PASS '
done
compile_target softmax-opt-mutation -DFIXED_PREFILL_MUTATION_SOFTMAX_PRE_SAT_SUM
if run_target softmax-opt-mutation; then
    if tr -d '\r' < "$out/softmax-opt-mutation.log" | grep -q '^FIXED_PREFILL_SOFTMAX_OPT_UNIT PASS '; then
        echo "softmax pre-saturation-sum mutation survived" >&2
        exit 1
    fi
fi
tr -d '\r' < "$out/softmax-opt-mutation.log" | grep -q 'panel sum mismatch'
echo "fixed prefill SOFTMAX_OPT Host + V73 simulator + mutation: PASS"
