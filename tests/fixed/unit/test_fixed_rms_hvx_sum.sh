#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=${RMS_TEST_OUT:-$(mktemp -d "$root/build/fixed-rms-hvx-sum.XXXXXX")}
mkdir -p "$out"
if [[ -z ${RMS_TEST_OUT:-} ]]; then trap 'rm -rf "$out"' EXIT; fi

flags=(-DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
       -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER
       -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED -DDECODER_BLOCK_FIXED_T512_RMS_HVX -DDECODER_BLOCK_FIXED_T512_RMS_HVX_SUM
       -DDECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD -DDECODER_BLOCK_FIXED_T512_RMS_OPT
       -DFIXED_PREFILL_SOFTMAX -DFIXED_PREFILL_FAKE_PIPELINE)
sources=("$root/src/fixed/dsp/fixed_prefill.c" "$root/src/fixed/dsp/fixed_kernels.c"
         "$root/src/fixed/dsp/fixed_prefill_kernels.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c"
         "$root/tests/fixed/unit/test_rms_hvx_guard.c")
gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -ffp-contract=off -fno-fast-math "${flags[@]}" -ffunction-sections -fdata-sections \
    -I"$root/src/common" -I"$root/src/fixed/dsp" "${sources[@]}" \
    -Wl,--gc-sections -lm -o "$out/test-host"
"$out/test-host"

sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
w() { wslpath -w "$1"; }
includes=()
for directory in "$root/src/common" "$root/src/fixed/dsp" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do
    includes+=("-I$(w "$directory")")
done
target_flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -fPIC -O2 -std=gnu99
              -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections
              -Wall -Wextra -Werror "${flags[@]}")
compile_target() {
    local name=$1 mutation=${2:-} objects=()
    for source in "${sources[@]}"; do
        local object=$out/$name-$(basename "$source" .c).o
        "$tool/hexagon-clang.exe" "${target_flags[@]}" $mutation "${includes[@]}" \
            -c "$(w "$source")" -o "$(w "$object")"
        objects+=("$(w "$object")")
    done
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared \
        -Wl,-Bsymbolic -Wl,--no-threads -Wl,--gc-sections -o "$(w "$out/$name.so")" \
        "${objects[@]}" -lc -lm
}
run_target() {
    local name=$1
    shift
    if ! (cd "$out" && timeout 300 "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval \
        --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 \
        --rtos "$(w "$out/osam.cfg")" \
        "$(w "$sdk")\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
        "$(w "$sdk")\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
        --./$name.so "$@" > "$name.log" 2>&1); then
        tr -d '\r' < "$out/$name.log" >&2
        return 1
    fi
}
printf '%s\n' \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$(w "$sdk")\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
compile_target rms-hvx-sum
run_target rms-hvx-sum
tr -d '\r' < "$out/rms-hvx-sum.log" | grep -q '^RMS_HVX_GUARD_AND_ADD_UNIT PASS '
compile_target rms-hvx-sum-mutation -DFIXED_PREFILL_MUTATION_RMS_NEW_ROOT_FALLBACK
if run_target rms-hvx-sum-mutation; then
    if tr -d '\r' < "$out/rms-hvx-sum-mutation.log" | grep -q '^RMS_HVX_GUARD_AND_ADD_UNIT PASS '; then
        echo "RMS new-root fallback mutation survived" >&2
        exit 1
    fi
fi
tr -d '\r' < "$out/rms-hvx-sum-mutation.log" | grep -q 'RMS mismatch'
echo "fixed RMS exact-root Host + V73 simulator + mutation: PASS"

target_flags+=(-DDECODER_BLOCK_FIXED_T512_RMS_CENTERED)
compile_target rms-centered
run_target rms-centered
tr -d '\r' < "$out/rms-centered.log" | grep -q '^RMS_HVX_GUARD_AND_ADD_UNIT PASS '
compile_target rms-centered-mutation -DFIXED_PREFILL_MUTATION_RMS_NEW_ROOT_FALLBACK
if run_target rms-centered-mutation; then
    if tr -d '\r' < "$out/rms-centered-mutation.log" | grep -q '^RMS_HVX_GUARD_AND_ADD_UNIT PASS '; then
        echo "centered RMS new-root fallback mutation survived" >&2
        exit 1
    fi
fi
tr -d '\r' < "$out/rms-centered-mutation.log" | grep -q 'RMS mismatch'

# The direct test includes fixed_prefill.c to inspect its private domain gate.
sources=("$root/src/fixed/dsp/fixed_kernels.c"
         "$root/src/fixed/dsp/fixed_prefill_kernels.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c"
         "$root/tests/fixed/unit/test_fixed_rms_domain.c")
for centered in 0 1; do
    extra=()
    if [[ $centered == 1 ]]; then extra+=(-DDECODER_BLOCK_FIXED_T512_RMS_CENTERED); fi
    gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
        -ffp-contract=off -fno-fast-math "${flags[@]}" "${extra[@]}" -ffunction-sections -fdata-sections \
        -I"$root/src/common" -I"$root/src/fixed/dsp" "${sources[@]}" \
        -Wl,--gc-sections -lm -o "$out/domain-host-$centered"
    "$out/domain-host-$centered"
    compile_target "rms-domain-$centered" "-UDECODER_BLOCK_FIXED_T512_RMS_CENTERED ${extra[*]}"
    run_target "rms-domain-$centered"
    tr -d '\r' < "$out/rms-domain-$centered.log" | grep '^RMS_DOMAIN_UNIT PASS '
done
echo "fixed RMS domain + both centered flags + exact-root mutations: PASS"

if [[ -n ${RMS_TEST_CORPUS:-} ]]; then
    for item in fixed_t512.bin hidden_short.f32; do
        key=$item
        if [[ $item == fixed_t512.bin ]]; then key=source/fixed-t512-profile-20261215.bin; fi
        expected_sha=$(awk -v key="$key" '$2 == key {print $1}' "$root/artifacts/manifest.sha256")
        test -n "$expected_sha"
        test "$(sha256sum "$RMS_TEST_CORPUS/$item" | awk '{print $1}')" = "$expected_sha"
        cp "$RMS_TEST_CORPUS/$item" "$out/$item"
    done
    sources=("$root/src/fixed/dsp/fixed_prefill.c" "$root/src/fixed/dsp/fixed_kernels.c"
             "$root/src/fixed/dsp/fixed_prefill_kernels.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c"
             "$root/tests/fixed/unit/test_fixed_rms_corpus.c")
    for centered in 0 1; do
        extra="-UDECODER_BLOCK_FIXED_T512_RMS_CENTERED"
        if [[ $centered == 1 ]]; then extra+=" -DDECODER_BLOCK_FIXED_T512_RMS_CENTERED"; fi
        compile_target "rms-corpus-$centered" "$extra"
        run_target "rms-corpus-$centered" ./fixed_t512.bin ./hidden_short.f32
        tr -d '\r' < "$out/rms-corpus-$centered.log" | grep '^RMS_CORPUS_UNIT PASS '
    done
fi
