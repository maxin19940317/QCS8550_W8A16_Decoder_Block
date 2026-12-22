#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/fixed-prefill-attention.XXXXXX")
fixture=$(mktemp -d "$root/build/fixed-t512-g3-fixture.XXXXXX")
rmdir "$fixture"
trap 'rm -rf "$out" "$fixture"' EXIT
OPENBLAS_NUM_THREADS=1 PYTHONPATH="$root/tools/fixed:$root/tools/common" /usr/bin/python3 \
    "$root/tools/fixed/generate_fixed_t512_g3_fixture.py" \
    --deterministic "$root/tests/fixed/source/fixed-t512-g3-contract.json" "$fixture"
PYTHONPATH="$root/tools/fixed:$root/tools/common:$root" /usr/bin/python3 -m unittest \
    tests.fixed.unit.test_generate_fixed_t512_g3_fixture -v
PYTHONPATH="$root/tools/fixed:$root/tools/common:$root" /usr/bin/python3 -O -m unittest \
    tests.fixed.unit.test_generate_fixed_t512_g3_fixture -v

gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_SOFTMAX \
    -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill_attention.c" \
    -lm -o "$out/test"
"$out/test" "$fixture"

gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_SOFTMAX \
    -DDECODER_BLOCK_FIXED_T512_AV_PREFIX \
    -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill_attention.c" \
    -lm -o "$out/test-av-prefix"
"$out/test-av-prefix" "$fixture"

gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_SOFTMAX \
    -DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_AV_PREFIX \
    -DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT -DDECODER_BLOCK_FIXED_T512_AV_ZP0 \
    -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill_attention.c" \
    -lm -o "$out/test-av-zp0"
"$out/test-av-zp0" "$fixture"

gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_SOFTMAX \
    -DDECODER_BLOCK_FIXED_T512_AV_PREFIX -DDECODER_BLOCK_FIXED_T512_AV_PANEL \
    -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill_attention.c" \
    -lm -o "$out/test-av-panel"
"$out/test-av-panel" "$fixture"

gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_SOFTMAX \
    -DDECODER_BLOCK_FIXED_T512_AV_PREFIX -DDECODER_BLOCK_FIXED_T512_SCORE_LUT \
    -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill_attention.c" \
    -lm -o "$out/test-score-lut"
"$out/test-score-lut" "$fixture"

gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_SOFTMAX \
    -DDECODER_BLOCK_FIXED_T512_AV_PREFIX -DDECODER_BLOCK_FIXED_T512_SCORE_LUT \
    -DDECODER_BLOCK_FIXED_T512_QK_INTEGER -DFIXED_PREFILL_QK_STATS \
    -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill_attention.c" \
    -lm -o "$out/test-qk-integer"
"$out/test-qk-integer" "$fixture"

gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_SOFTMAX \
    -DDECODER_BLOCK_FIXED_T512_AV_PREFIX -DDECODER_BLOCK_FIXED_T512_KV_PANELS \
    -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill_attention.c" \
    -lm -o "$out/test-kv-panels"
"$out/test-kv-panels" "$fixture"

gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_SOFTMAX \
    -DDECODER_BLOCK_FIXED_T512_AV_PREFIX -DDECODER_BLOCK_FIXED_T512_KV_PANELS \
    -DDECODER_BLOCK_FIXED_T512_QK_INTEGER -DFIXED_PREFILL_QK_STATS \
    -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill_attention.c" \
    -lm -o "$out/test-qk-integer-kv-panels"
"$out/test-qk-integer-kv-panels" "$fixture"

gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_SOFTMAX \
    -DDECODER_BLOCK_FIXED_T512_DUMP=7 \
    -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill_attention.c" \
    -lm -o "$out/test-dump"
"$out/test-dump" "$fixture"

gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_HMX_PROBE_CROP -DFIXED_PREFILL_SOFTMAX \
    -DDECODER_BLOCK_FIXED_T512_DUMP=7 -DFIXED_PREFILL_QK_POISON_MUTATION \
    -I"$root/src/common" -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill_attention.c" \
    -lm -o "$out/test-dump-mutation"
if "$out/test-dump-mutation" "$fixture" > "$out/qk-poison-mutation.txt" 2>&1; then
    echo 'QK poison mutation survived' >&2
    exit 1
fi
