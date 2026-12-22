#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out="$root/build/r7-rms-device-report-20261218"
corpus=${RMS_TEST_CORPUS:-"$root/build/task-8b-device-sidecar/input"}
mkdir -p "$out"
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
w() { wslpath -w "$1"; }
flags=(-DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
    -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER
    -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED -DDECODER_BLOCK_FIXED_T512_RMS_HVX
    -DDECODER_BLOCK_FIXED_T512_RMS_HVX_SUM -DDECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD
    -DDECODER_BLOCK_FIXED_T512_RMS_OPT -DFIXED_PREFILL_SOFTMAX -DFIXED_PREFILL_FAKE_PIPELINE)
includes=()
for directory in "$root/src/common" "$root/src/fixed/dsp" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do
    includes+=("-I$(w "$directory")")
done
for item in fixed_t512.bin hidden_short.f32; do
    key=$item
    if [[ $item == fixed_t512.bin ]]; then key=source/fixed-t512-profile-20261215.bin; fi
    expected=$(awk -v key="$key" '$2 == key {print $1}' "$root/artifacts/manifest.sha256")
    test -n "$expected"
    test "$(sha256sum "$corpus/$item" | awk '{print $1}')" = "$expected"
    cp "$corpus/$item" "$out/$item"
done
for kind in domain corpus; do
    sources=("$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c"
        "$root/src/fixed/dsp/fixed_prefill_softmax.c" "$root/tests/fixed/unit/test_fixed_rms_$kind.c")
    if [[ $kind == corpus ]]; then sources+=("$root/src/fixed/dsp/fixed_prefill.c"); fi
    for centered in 0 1; do
        name=device-$kind$centered
        extra=()
        if [[ $centered == 1 ]]; then extra+=(-DDECODER_BLOCK_FIXED_T512_RMS_CENTERED); fi
        objects=()
        for source in "${sources[@]}"; do
            object=$out/$name-$(basename "$source" .c).o
            "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -mhvx-length=128B -fPIC -O2 \
                -std=gnu99 -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections \
                -Wall -Wextra -Werror "${flags[@]}" "${extra[@]}" "${includes[@]}" \
                -c "$(w "$source")" -o "$(w "$object")"
            objects+=("$(w "$object")")
        done
        "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared -Wl,-Bsymbolic \
            -Wl,--no-threads -Wl,--gc-sections -o "$(w "$out/$name.so")" "${objects[@]}" -lc -lm
        gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
            -ffp-contract=off -fno-fast-math -ffunction-sections -fdata-sections \
            "${flags[@]}" "${extra[@]}" -I"$root/src/common" -I"$root/src/fixed/dsp" \
            "${sources[@]}" -Wl,--gc-sections -lm -o "$out/$name-host"
        args=()
        if [[ $kind == corpus ]]; then args+=("$out/fixed_t512.bin" "$out/hidden_short.f32"); fi
        "$out/$name-host" "${args[@]}" > "$out/$name-host-default.log" 2>&1
        "$out/$name-host" "${args[@]}" "$out/$name-host.txt" > "$out/$name-host-report.log" 2>&1
        grep -q "PASS .*mismatched=0 centered=$centered target_hvx=0" "$out/$name-host.txt"
        if "$out/$name-host" "${args[@]}" "$out/missing-directory/report.txt" \
                > "$out/$name-host-write-failure.log" 2>&1; then
            echo "report write failure not propagated: $name" >&2
            exit 1
        fi
    done
done
sha256sum "$out"/device-*.so > "$out/binaries.sha256"
echo "REPORT_BINARIES_READY $out"
printf '%s\n' \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$(w "$sdk")\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
for kind in domain corpus; do
    for centered in 0 1; do
        name=device-$kind$centered
        args=()
        if [[ $kind == corpus ]]; then args+=(./fixed_t512.bin ./hidden_short.f32); fi
        report="$name-sim.txt"
        # A new report path prevents accepting a stale PASS from an earlier run.
        test ! -e "$out/$report"
        (cd "$out" && timeout 300 "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval \
            --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 \
            --rtos "$(w "$out/osam.cfg")" \
            "$(w "$sdk")\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
            "$(w "$sdk")\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
            --./$name.so "${args[@]}" "./$report" > "$name-sim.log" 2>&1)
        grep -q "PASS .*mismatched=0 centered=$centered target_hvx=1" "$out/$report"
        cat "$out/$report"
    done
done
echo "RMS_REPORT_HOST_AND_V73_SIM PASS"
