#!/usr/bin/env bash
# Host unit tests of the QNN fixed reference primitives (gcc only).
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/qnn-unit.XXXXXX")
trap 'rm -rf "$out"' EXIT
for name in codec linear; do
    g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -I "$root/tools/fixed/qnn_fixed" \
        "$root/tests/fixed/unit/test_qnn_$name.cpp" -o "$out/$name"
    "$out/$name"
done
gcc -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_softmax.c" "$root/tests/fixed/unit/test_prefill_softmax.c" -lm \
    -o "$out/prefill_softmax"
"$out/prefill_softmax"
gcc -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror \
    -DDECODER_BLOCK_FIXED_T512_SOFTMAX_DIRECT_LOOKUP -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_softmax.c" "$root/tests/fixed/unit/test_prefill_softmax.c" -lm \
    -o "$out/prefill_softmax-direct-lookup"
"$out/prefill_softmax-direct-lookup"
