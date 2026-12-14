#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$root/build/test-softmax-hvx-host
mkdir -p "$out"
cc -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off \
    -I"$root/src/dynamic/dsp" -I"$root/tests/dynamic/unit/fixtures" \
    "$root/tests/dynamic/unit/test_softmax_hvx_host.c" -lm -o "$out/test"
"$out/test"
