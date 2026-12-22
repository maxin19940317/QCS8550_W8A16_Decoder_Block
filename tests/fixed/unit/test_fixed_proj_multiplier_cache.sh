#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out="$root/build/test-fixed-proj-multiplier-cache"
mkdir -p "$out"
gcc -std=c11 -O2 -Wall -Wextra -Werror -ffp-contract=off \
    -DDECODER_BLOCK_FIXED_PROJ_FAST_CODE \
    -I"$root/src/fixed/dsp" -I"$root/src/common" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_proj_multiplier_cache.c" \
    -lm -o "$out/test"
"$out/test"
