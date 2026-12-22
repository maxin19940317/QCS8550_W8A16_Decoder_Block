#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out="$root/build/r7-av-residency-20261218"
mkdir -p "$out"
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
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99
       -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L
       -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_AV_FAULT_INJECTION
       -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
       -DDECODER_BLOCK_FIXED_T512_AV_PANEL -DDECODER_BLOCK_FIXED_T512_AV_PREFIX
       -DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT -DDECODER_BLOCK_FIXED_T512_AV_ZP0
       -DDECODER_BLOCK_FIXED_T512_KV_PANELS)
printf '%s\n' \
    "$(w "$tool/../lib/iss/qtimer.dll") --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$(w "$tool/../lib/iss/l2vic.dll") 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$(w "$sdk/rtos/qurt/computev73/debugger/Win/qurt_model.dll")" > "$out/osam.cfg"
for variant in baseline resident; do
    extra=()
    if [[ $variant == resident ]]; then extra+=(-DDECODER_BLOCK_FIXED_T512_AV_GQA_RESIDENT); fi
    "$tool/hexagon-clang.exe" "${flags[@]}" "${extra[@]}" "${includes[@]}" \
        -c "$(w "$root/tests/fixed/unit/test_r7_av_residency.c")" -o "$(w "$out/$variant.o")"
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared \
        -Wl,-Bsymbolic -Wl,--no-threads -o "$(w "$out/$variant.so")" "$(w "$out/$variant.o")" \
        "$(w "$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a")" -lc -lm
    (cd "$out" && timeout 600 "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval \
        --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 \
        --rtos "$(w "$out/osam.cfg")" \
        "$(w "$sdk/rtos/qurt/computev73/sdksim_bin/runelf.pbn")" -- \
        "$(w "$sdk/libs/run_main_on_hexagon/ship/hexagon_toolv19_v73/run_main_on_hexagon_sim")" \
        --./$variant.so > "$variant.log" 2>&1)
    tr -d '\r' < "$out/$variant.log" | grep '^AV\|^R7_AV'
    tr -d '\r' < "$out/$variant.log" | grep -q '^R7_AV_RESIDENCY PASS$'
done
