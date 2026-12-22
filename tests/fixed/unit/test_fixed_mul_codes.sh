#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(mktemp -d "$root/build/fixed-mul-codes.XXXXXX")
trap 'rm -rf "$out"' EXIT
common=(-std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/src/fixed/dsp" -I"$root/src/common"
        "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_mul_codes.c" -lm)
gcc "${common[@]}" -o "$out/exact"
"$out/exact"
gcc -DFIXED_MUL_CODES_MUTATION=1 "${common[@]}" -o "$out/mutation"
"$out/mutation"
gcc -DDECODER_BLOCK_FIXED_ROPE_MUL_CACHE "${common[@]}" -o "$out/head-reuse"
"$out/head-reuse"
