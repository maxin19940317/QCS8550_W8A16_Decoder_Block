#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
out=$(mktemp -d "$root/build/fixed-lifecycle.XXXXXX")
"$sdk/ipc/fastrpc/qaic/Ubuntu/qaic" -D QCS_DECODER_FIXED_SESSION -I "$sdk/incs" -o "$out" "$root/src/common/qcs_decoder_block.idl"
for option in DECODER_BLOCK_FIXED_PERF_BURST DECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_TURBO OWNER PROFILE; do
    name=${option%%=*}
    extra=()
    if [[ $option == OWNER ]]; then
        option=DECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_TURBO
        extra=(-DFIXED_SESSION_TEST_THREAD)
    fi
    if [[ $option == PROFILE ]]; then
        option=DECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_TURBO
        extra=(-DDECODER_BLOCK_PROFILE -I"$root/tests/fixed/integration")
    fi
    gcc -std=gnu99 -O1 -g -Wall -Wextra -Werror -pthread \
        -fsanitize=address,undefined -fno-omit-frame-pointer -D"$option" "${extra[@]}" \
        -I"$root/src/common" -I"$root/src/fixed/dsp" -I"$out" \
        -isystem "$sdk/incs" -isystem "$sdk/incs/stddef" \
        "$root/src/fixed/rpc/service_fixed.c" "$root/tests/fixed/integration/test_fixed_lifecycle.c" \
        -o "$out/$name"
    ASAN_OPTIONS=detect_leaks=1 "$out/$name" > "$out/$name.log" 2>&1
    cat "$out/$name.log"
done
echo "lifecycle evidence: $out"
