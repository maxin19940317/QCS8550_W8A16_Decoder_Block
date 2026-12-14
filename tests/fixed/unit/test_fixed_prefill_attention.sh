#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/fixed-prefill-attention.XXXXXX")
fixture=$(mktemp -d "$root/build/fixed-t512-g3-fixture.XXXXXX")
rmdir "$fixture"
trap 'rm -rf "$out" "$fixture"' EXIT
trial=${FIXED_T512_TRIAL:-"$root/../QCS8550_Decoder_Quant/build/wt-qnn-q3-batch-kv/build/q3-t512-reset-range-trial"}
OPENBLAS_NUM_THREADS=1 PYTHONPATH="$root/tools/fixed:$root/tools/common" /usr/bin/python3 \
    "$root/tools/fixed/generate_fixed_t512_g3_fixture.py" "$trial" \
    "$root/build/device-inputs/hidden_short.f32" "$fixture"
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
