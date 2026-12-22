#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(mktemp -d "$root/build/fixed-prefill-unit.XXXXXX")
trap 'rm -rf "$out"' EXIT

pipeline_flags=(-DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
    -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER
    -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    -DDECODER_BLOCK_FIXED_T512_PROJ_HVX -DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE
    -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA -DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
    -DFIXED_PREFILL_SOFTMAX -DFIXED_PREFILL_HMX_FAKE)
compile_pipeline_test() {
    local name=$1 mutation=${2:-} sanitizer=${3:-}
    gcc -std=c11 -O1 -g -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
        "${pipeline_flags[@]}" $mutation $sanitizer -ffunction-sections -fdata-sections \
        -I"$root/src/common" -I"$root/src/fixed/dsp" \
        "$root/src/fixed/dsp/fixed_prefill.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
        "$root/src/fixed/dsp/fixed_prefill_softmax.c" "$root/src/fixed/dsp/fixed_project.c" \
        "$root/src/fixed/dsp/fixed_attention.c" "$root/src/fixed/dsp/fixed_kernels.c" \
        "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
        "$root/tests/fixed/unit/test_fixed_prefill_pipeline.c" \
        -Wl,--gc-sections -lm -pthread -o "$out/$name"
}
compile_pipeline_test pipeline
(timeout 120 "$out/pipeline")
compile_pipeline_test pipeline-mutation -DFIXED_PREFILL_MUTATION_PROJ_PIPE_REWRITE
if (cd "$out" && timeout 120 ./pipeline-mutation >pipeline-mutation.log 2>&1); then
    echo "projection pipeline pointer-rewrite mutation survived" >&2
    exit 1
fi
grep -q 'second, 256, 512) != 0' "$out/pipeline-mutation.log"
tsan_runtime=$(gcc -print-file-name=libtsan_preinit.o)
if [[ -f $tsan_runtime ]]; then
    compile_pipeline_test pipeline-tsan '' -fsanitize=thread
    (cd "$out" && TSAN_OPTIONS=halt_on_error=1 timeout 180 ./pipeline-tsan)
else
    echo "projection pipeline TSan: NOT RUN (libtsan_preinit.o unavailable)"
fi
echo "fixed prefill projection pipeline unit + mutation: PASS"

for variant in control candidate 4 8 parallel input blocks32 blocks32-hvx direct rope-inplace rope-inplace-parallel swiglu-parallel; do
    flags=()
    if [[ $variant != control ]]; then
        flags=(-DDECODER_BLOCK_FIXED_T512_AV_PREFIX -DDECODER_BLOCK_FIXED_T512_KV_PANELS \
               -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER \
               -DDECODER_BLOCK_FIXED_T512_SCORE_LUT -DDECODER_BLOCK_FIXED_T512_QK_INTEGER \
               -DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER -DDECODER_BLOCK_FIXED_T512_ROPE_MAP \
               -DDECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER -DDECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER \
               -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED)
    fi
    if [[ $variant == parallel || $variant == input || $variant == blocks32 || $variant == blocks32-hvx || $variant == rope-inplace-parallel || $variant == swiglu-parallel ]]; then
        flags+=(-DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS -DDECODER_BLOCK_FIXED_T512_FFN_GROUP=4)
    elif [[ $variant != control && $variant != direct ]]; then
        flags+=(-DDECODER_BLOCK_FIXED_T512_PROJ_HVX)
    fi
    if [[ $variant == direct ]]; then
        flags+=(-DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_PROJ_DIRECT)
    fi
    if [[ $variant == blocks32 || $variant == blocks32-hvx ]]; then
        flags+=(-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32)
    fi
    if [[ $variant == blocks32-hvx ]]; then
        flags+=(-DDECODER_BLOCK_FIXED_T512_PROJ_HVX)
    fi
    if [[ $variant == input ]]; then
        flags+=(-DDECODER_BLOCK_FIXED_T512_INPUT_HVX -DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL)
    fi
    if [[ $variant == swiglu-parallel ]]; then
        flags+=(-DDECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL)
    fi
    if [[ $variant == rope-inplace || $variant == rope-inplace-parallel ]]; then
        flags+=(-DDECODER_BLOCK_FIXED_T512_ROPE_INPLACE)
    fi
    if [[ $variant == [48] ]]; then flags+=("-DDECODER_BLOCK_FIXED_T512_FFN_GROUP=$variant"); fi
    gcc -std=c11 -O1 -g -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L "${flags[@]}" \
        -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_TEST_HOOKS -DFIXED_PREFILL_FAKE_PIPELINE \
        -DFIXED_PREFILL_SOFTMAX -I"$root/src/common" -I"$root/src/fixed/dsp" \
        "$root/src/fixed/dsp/fixed_prefill.c" "$root/src/fixed/dsp/fixed_prefill_hmx.c" \
        "$root/src/fixed/dsp/fixed_prefill_kernels.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c" \
        "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
        "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_prefill.c" \
        -lm -o "$out/test-$variant"
    "$out/test-$variant"
done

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
