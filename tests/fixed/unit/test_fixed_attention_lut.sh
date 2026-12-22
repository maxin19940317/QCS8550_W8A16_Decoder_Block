#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/fixed-attention-lut-unit.XXXXXX")
trap 'rm -rf "$out"' EXIT

gcc -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off -DDECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT \
    -I"$root/src/fixed/dsp" -I"$root/src/common" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_attention_lut.c" \
    -lm -o "$out/test"
"$out/test"
