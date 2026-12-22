#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/fixed-decode-hmx-unit.XXXXXX")
trap 'rm -rf "$out"' EXIT

build_and_run() {
    name=$1
    shift
    gcc -std=c11 -O2 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L "$@" \
        -DFIXED_PREFILL_HMX_FAKE -I"$root/src/fixed/dsp" -I"$root/src/common" \
        "$root/src/fixed/dsp/fixed_project.c" \
        "$root/src/fixed/dsp/fixed_attention.c" \
        "$root/src/fixed/dsp/fixed_kernels.c" \
        "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
        "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
        "$root/tests/fixed/unit/test_fixed_decode_hmx.c" -lm -o "$out/$name"
    "$out/$name"
}
build_and_run all -DDECODER_BLOCK_FIXED_HMX_PROJ
