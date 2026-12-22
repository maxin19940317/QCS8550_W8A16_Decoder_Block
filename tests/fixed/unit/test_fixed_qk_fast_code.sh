#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/fixed-qk-fast-code-unit.XXXXXX")
trap 'rm -rf "$out"' EXIT

gcc -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off -DDECODER_BLOCK_FIXED_QK_FAST_CODE \
    -I"$root/src/fixed/dsp" -I"$root/src/common" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_qk_fast_code.c" \
    -lm -o "$out/test"
"$out/test"
