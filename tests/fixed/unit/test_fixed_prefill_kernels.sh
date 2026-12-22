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

for variant in map cos sin both inplace; do
    flags=(-DDECODER_BLOCK_FIXED_T512_ROPE_MAP -DFIXED_PREFILL_ROPE_STATS)
    if [[ $variant == cos || $variant == both || $variant == inplace ]]; then flags+=(-DDECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER); fi
    if [[ $variant == sin || $variant == both || $variant == inplace ]]; then flags+=(-DDECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER); fi
    if [[ $variant == inplace ]]; then flags+=(-DDECODER_BLOCK_FIXED_T512_ROPE_INPLACE); fi
    gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror "${flags[@]}" \
        -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_kernels.c" \
        "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
        "$root/tests/fixed/unit/test_fixed_prefill_kernels.c" -lm -o "$out/test-rope-$variant"
    "$out/test-rope-$variant" "$root/build/device-inputs/hidden_short.f32" "$fixture"
done

for variant in control candidate integer; do
    flags=()
    if [[ $variant == candidate ]]; then
        flags=(-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DPROJECTION_TEST_WRAP_ALLOC -Wl,--wrap=malloc)
    elif [[ $variant == integer ]]; then
        flags=(-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER
               -DFIXED_PREFILL_PROJECT_STATS -DPROJECTION_TEST_WRAP_ALLOC -Wl,--wrap=malloc)
    fi
    gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror "${flags[@]}" \
        -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_kernels.c" \
        "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
        "$root/tests/fixed/unit/test_fixed_prefill_projection_ab.c" -lm -o "$out/projection-$variant"
    "$out/projection-$variant" > "$out/projection-$variant.bin"
done
cmp "$out/projection-control.bin" "$out/projection-candidate.bin"
cmp "$out/projection-control.bin" "$out/projection-integer.bin"

gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
    -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER \
    -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32 \
    -DFIXED_PREFILL_PROJECT_STATS \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_projection_ab.c" -lm \
    -o "$out/projection-blocks32"
"$out/projection-blocks32" > "$out/projection-blocks32.bin"
cmp "$out/projection-control.bin" "$out/projection-blocks32.bin"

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
