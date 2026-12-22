#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/fixed-softmax-lut-unit.XXXXXX")
trap 'rm -rf "$out"' EXIT

sources=("$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_softmax_lut.c")
includes=(-I"$root/src/fixed/dsp" -I"$root/src/common")
flags=(-std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off -DDECODER_BLOCK_FIXED_SOFTMAX_LUT)
gcc "${flags[@]}" "${includes[@]}" "${sources[@]}" -lm -o "$out/test-baseline"
"$out/test-baseline"
gcc "${flags[@]}" -DDECODER_BLOCK_FIXED_SOFTMAX_FAST_CODE "${includes[@]}" "${sources[@]}" -lm -o "$out/test-fast"
"$out/test-fast"
gcc "${flags[@]}" -DDECODER_BLOCK_FIXED_SOFTMAX_FAST_CODE -DDECODER_BLOCK_FIXED_SOFTMAX_RECIP_SUM \
    "${includes[@]}" "${sources[@]}" -lm -o "$out/test-recip-sum"
"$out/test-recip-sum"
