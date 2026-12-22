#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
chunk=${1:-256}
case $chunk in 128|256|512) ;; *) exit 2 ;; esac
out=$(mktemp -d "$root/build/fixed-proj-pipeline-sim.XXXXXX")
trap 'rm -rf "$out"' EXIT

sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
w() { wslpath -w "$1"; }
includes=()
for directory in "$root/src/common" "$root/src/fixed/dsp" "$sdk/incs" "$sdk/incs/stddef" \
    "$sdk/rtos/qurt/computev73/include" "$sdk/rtos/qurt/computev73/include/qurt" \
    "$sdk/rtos/qurt/computev73/include/posix"; do
    includes+=("-I$(w "$directory")")
done
flags=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -fPIC -O2 -std=gnu99
       -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L
       -DFIXED_THREADS -DFIXED_PREFILL_SOFTMAX -DFIXED_PREFILL_HMX_FAKE
       -DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS="$chunk"
       -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
       -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER
       -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
       -DDECODER_BLOCK_FIXED_T512_PROJ_HVX -DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE
       -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA -DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE)
sources=("$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_project.c"
         "$root/src/fixed/dsp/fixed_prefill.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c"
         "$root/src/fixed/dsp/fixed_prefill_softmax.c" "$root/src/fixed/dsp/fixed_attention.c"
         "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/common/linear_hvx.c"
         "$root/tests/fixed/unit/test_fixed_prefill_pipeline.c")
objects=()
for source in "${sources[@]}"; do
    object=$out/$(basename "$source" .c).o
    "$tool/hexagon-clang.exe" "${flags[@]}" "${includes[@]}" \
        -c "$(w "$source")" -o "$(w "$object")"
    objects+=("$(w "$object")")
done
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -mhvx -fPIC -shared \
    -Wl,-Bsymbolic -Wl,--no-threads -o "$(w "$out/proj-pipeline.so")" "${objects[@]}" -lc -lm
printf '%s\n' \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\qtimer.dll --csr_base=0xFC900000 --irq_p=1 --freq=19200000 --cnttid=1" \
    "$(w "$sdk")\\tools\\HEXAGON_Tools\\19.0.07\\Tools\\lib\\iss\\l2vic.dll 32 0xab010000" > "$out/q6ss.cfg"
printf '%s\n' "$(w "$sdk")\\rtos\\qurt\\computev73\\debugger\\Win\\qurt_model.dll" > "$out/osam.cfg"
if ! (cd "$out" && timeout 1800 "$tool/hexagon-sim.exe" -mv73na_1 --simulated_returnval \
    --usefs "$(w "$out")" --cosim_file "$(w "$out/q6ss.cfg")" --l2tcm_base 0xd800 \
    --rtos "$(w "$out/osam.cfg")" \
    "$(w "$sdk")\\rtos\\qurt\\computev73\\sdksim_bin\\runelf.pbn" -- \
    "$(w "$sdk")\\libs\\run_main_on_hexagon\\ship\\hexagon_toolv19_v73\\run_main_on_hexagon_sim" \
    --./proj-pipeline.so > proj-pipeline.log 2>&1); then
    tr -d '\r' < "$out/proj-pipeline.log" >&2
    exit 1
fi
tr -d '\r' < "$out/proj-pipeline.log" | grep -q '^FIXED_PREFILL_PIPELINE_UNIT PASS$'
echo "fixed projection pipeline QuRT V73 concurrency + fault matrix: PASS"
