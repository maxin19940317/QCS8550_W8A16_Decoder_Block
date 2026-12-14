#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/fixed-prefill-hmx-unit.XXXXXX")
trap 'rm -rf "$out"' EXIT

gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L -DFIXED_PREFILL_HMX_FAKE \
    -DFIXED_PREFILL_HMX_PROBE_CROP \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_hmx.c" -lm -o "$out/test"
"$out/test"

gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L -DFIXED_PREFILL_HMX_FAKE \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_hmx.c" -lm -o "$out/real-shapes"
"$out/real-shapes" shape-only

gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L -DFIXED_PREFILL_HMX_FAKE \
    -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_HMX_SWAP_PLANES \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_hmx.c" -lm -o "$out/swap-planes"
if "$out/swap-planes" >"$out/swap-planes.txt" 2>&1; then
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
echo "fixed prefill Hexagon compile: PASS"

winsdk=$(w "$sdk")
sim_flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -fPIC -O2 -std=gnu99 \
           -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
           -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP)
sim_objects=()
for source in "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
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
    --./libfixed-prefill-hmx-unit.so > sim-report.txt 2>&1)
tr -d '\r' < "$out/sim-report.txt" | grep -q '^FIXED_PREFILL_HMX_UNIT PASS$'
echo "fixed prefill HVX simulator unit: PASS"
