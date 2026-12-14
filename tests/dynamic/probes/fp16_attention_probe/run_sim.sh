#!/usr/bin/env bash
# Build the isolated FP16 attention HMX probe and run it on the v73 QuRT simulator.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
sha256sum --quiet -c - <<SUMS
ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c  $hexkl/include/hexkl_micro.h
e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262  $lib
SUMS
out=$(realpath -m "${1:?output directory}")
mkdir "$out"

w() { wslpath -w "$1"; }
winsdk=$(w "$sdk")
include=()
for d in "$hexkl/include" "$sdk/incs" "$sdk/incs/stddef" "$sdk/rtos/qurt/computev73/include" \
    "$sdk/rtos/qurt/computev73/include/qurt" "$sdk/rtos/qurt/computev73/include/posix"; do
    include+=("-I$(w "$d")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -mhmx -fPIC -O2 -std=gnu99 -ffp-contract=off -fno-fast-math
    -Wall -Wextra -Werror -DFP16_ATTN_PROBE_REPS=1)
printf '%s\n' "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$winsdk\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$winsdk\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"

run() {
    local name=$1
    shift
    "$tool/hexagon-clang.exe" "${flags[@]}" "$@" "${include[@]}" -c \
        "$(w "$root/tests/dynamic/probes/fp16_attention_probe/probe.c")" -o "$(w "$out/$name.o")"
    "$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhmx -fPIC -shared -Wl,-Bsymbolic -Wl,--no-threads \
        -o "$(w "$out/lib$name.so")" "$(w "$out/$name.o")" "$(w "$lib")" -lm -lc
    (cd "$out" && "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval --usefs "$(w "$out")" \
        --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 --rtos "$(w "$out/osam.cfg")" \
        "$winsdk\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
        "$winsdk\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
        "--./lib$name.so" > "$out/$name.txt" 2>&1) || true
    grep -E '^(FP16_ATTN_PROBE|CASE)' "$out/$name.txt"
}

run probe
grep -q '^FP16_ATTN_PROBE cases=6 failed=0 setup=0 unlock=0' "$out/probe.txt"
run mutant -DFP16_ATTN_PROBE_MUT
grep -Eq '^FP16_ATTN_PROBE cases=6 failed=[1-9][0-9]* setup=0 unlock=0' "$out/mutant.txt"
python3 "$root/tools/dynamic/analyze_fp16_attention_probe.py" "$out/probe.txt" --json > "$out/analysis.json"
echo 'FP16_ATTN_PROBE_SIM PASS'
