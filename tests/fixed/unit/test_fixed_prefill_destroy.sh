#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(mktemp -d "$root/build/fixed-prefill-destroy.XXXXXX")
trap 'rm -rf "$out"' EXIT
for variant in real fake live; do
    flags=()
    sources=()
    if [[ $variant == fake ]]; then flags+=(-DFIXED_PREFILL_FAKE_PIPELINE); fi
    if [[ $variant == live ]]; then
        flags+=(-DFIXED_PREFILL_DESTROY_LIVE_POOL -DDECODER_BLOCK_FIXED_T512
            -DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE
            -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED
            -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32 -DDECODER_BLOCK_FIXED_T512_PROJ_HVX
            -DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA
            -DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE)
        sources=("$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c"
            "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c"
            "$root/src/fixed/dsp/fixed_prefill_softmax.c")
    fi
    gcc -std=c11 -O1 -g -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
        -DFIXED_PREFILL_TEST_HOOKS -DFIXED_PREFILL_SOFTMAX "${flags[@]}" \
        -ffunction-sections -fdata-sections -I"$root/src/common" -I"$root/src/fixed/dsp" \
        "$root/tests/fixed/unit/test_fixed_prefill_destroy.c" "${sources[@]}" \
        -Wl,--gc-sections -lm -pthread -o "$out/$variant"
    "$out/$variant"
done
