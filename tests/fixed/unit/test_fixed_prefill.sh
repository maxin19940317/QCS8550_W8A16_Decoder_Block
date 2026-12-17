#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(mktemp -d "$root/build/fixed-prefill-unit.XXXXXX")
trap 'rm -rf "$out"' EXIT

gcc -std=c11 -O1 -g -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_TEST_HOOKS -DFIXED_PREFILL_FAKE_PIPELINE \
    -DFIXED_PREFILL_SOFTMAX -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill.c" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill.c" \
    -lm -o "$out/test"
"$out/test"

gcc -std=c11 -O1 -g -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DDECODER_BLOCK_FIXED_T512_INPUT_HVX -DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_TEST_HOOKS -DFIXED_PREFILL_FAKE_PIPELINE \
    -DFIXED_PREFILL_SOFTMAX -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill.c" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill.c" \
    -lm -o "$out/test-input"
"$out/test-input"

gcc -std=c11 -O1 -g -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DDECODER_BLOCK_FIXED_T512_DUMP=1 -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_TEST_HOOKS \
    -DFIXED_PREFILL_FAKE_PIPELINE -DFIXED_PREFILL_SOFTMAX \
    -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill.c" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill_diagnostic.c" \
    -lm -o "$out/test-diagnostic"
"$out/test-diagnostic"

# The production dispatcher must resolve every Task 3-5 fixed interface in one linked object.
gcc -std=c11 -O1 -g -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L -r \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_SOFTMAX -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill.c" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" -o "$out/fixed_prefill_core.o"
if nm -u "$out/fixed_prefill_core.o" | grep -q ' fixed_'; then
    nm -u "$out/fixed_prefill_core.o" | grep ' fixed_' >&2
    exit 1
fi
echo "fixed prefill core link surface: PASS"
