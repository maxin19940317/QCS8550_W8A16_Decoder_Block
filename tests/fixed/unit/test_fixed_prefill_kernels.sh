#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/fixed-prefill-kernels.XXXXXX")
fixture=$(mktemp -d "$root/build/fixed-prefill-fixture.XXXXXX")
rmdir "$fixture"
trap 'rm -rf "$out" "$fixture"' EXIT
trial=${FIXED_T512_TRIAL:-"$root/../QCS8550_Decoder_Quant/build/wt-qnn-q3-batch-kv/build/q3-t512-reset-range-trial"}

python3 "$root/tests/fixed/unit/test_generate_fixed_prefill_fixture.py"
python3 -O "$root/tests/fixed/unit/test_generate_fixed_prefill_fixture.py"
OPENBLAS_NUM_THREADS=1 PYTHONPATH="$root/tools/fixed:$root/tools/common" /usr/bin/python3 \
    "$root/tools/fixed/generate_fixed_prefill_fixture.py" \
    "$trial" "$root/build/device-inputs/hidden_short.f32" "$fixture"

gcc -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_kernels.c" -lm -o "$out/test"
"$out/test" "$root/build/device-inputs/hidden_short.f32" "$fixture"

for mutation in 1 2 3 4 5; do
    gcc -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror \
        -DFIXED_PREFILL_MUTATION="$mutation" -I"$root/src/fixed/dsp" \
        "$root/src/fixed/dsp/fixed_kernels.c" \
        "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
        "$root/tests/fixed/unit/test_fixed_prefill_kernels.c" -lm -o "$out/mutation-$mutation"
    if "$out/mutation-$mutation" "$root/build/device-inputs/hidden_short.f32" "$fixture" \
            >"$out/mutation-$mutation.txt" 2>&1; then
        echo "fixed prefill mutation $mutation survived" >&2
        exit 1
    fi
done
echo "fixed prefill mutations: PASS (5 caught)"
