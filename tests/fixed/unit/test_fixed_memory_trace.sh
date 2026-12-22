#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
out=$(mktemp -d "$root/build/fixed-memory-trace-unit.XXXXXX")
trap 'rm -rf "$out"' EXIT

flags=(-DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16 -DDECODER_BLOCK_FIXED_T512
       -DDECODER_BLOCK_PROFILE -DDECODER_BLOCK_FIXED_T512_MEMORY_TRACE)
gcc -std=c11 -O2 -Wall -Wextra -Werror "${flags[@]}" -I"$root/src/common" -I"$root/src/fixed/host" \
    "$root/tests/fixed/unit/test_fixed_memory_trace.c" -o "$out/writer"
"$out/writer"

python3 "$root/tests/fixed/integration/fixed_images.py" "$out"
"$sdk/ipc/fastrpc/qaic/Ubuntu/qaic" -I "$sdk/incs" -o "$out" "$root/src/common/qcs_decoder_block.idl"
gcc -std=gnu11 -O1 -g -ffp-contract=off -Wall -Wextra -Werror -Wno-enum-compare \
    -D_POSIX_C_SOURCE=200809L "${flags[@]}" \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_FAKE_PIPELINE -DFIXED_PREFILL_SOFTMAX \
    -I"$root/src/fixed/dsp" -I"$root/src/common" -I"$root/src/fixed/host" -I"$out" \
    -I"$root/tests/fixed/integration" -isystem "$sdk/incs" -isystem "$sdk/incs/stddef" \
    "$root/src/fixed/rpc/service_fixed.c" "$root/src/fixed/dsp/fixed_block.c" \
    "$root/src/fixed/dsp/fixed_prefill.c" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_project.c" \
    "$root/src/fixed/dsp/fixed_attention.c" "$root/tests/fixed/integration/test_fixed_service.c" \
    -lm -o "$out/service"
"$out/service" "$out/fixed_weights.bin" "$out/fixed_t512.bin"
echo "fixed memory trace: PASS"
