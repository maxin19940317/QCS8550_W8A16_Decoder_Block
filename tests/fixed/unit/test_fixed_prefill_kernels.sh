#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/fixed-prefill-kernels.XXXXXX")
trap 'rm -rf "$out"' EXIT

gcc -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_kernels.c" -lm -o "$out/test"
"$out/test"

for mutation in 1 2 3; do
    gcc -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror \
        -DFIXED_PREFILL_MUTATION="$mutation" -I"$root/src/fixed/dsp" \
        "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
        "$root/tests/fixed/unit/test_fixed_prefill_kernels.c" -lm -o "$out/mutation-$mutation"
    if "$out/mutation-$mutation" >"$out/mutation-$mutation.txt" 2>&1; then
        echo "fixed prefill mutation $mutation survived" >&2
        exit 1
    fi
done
echo "fixed prefill mutations: PASS (3 caught)"
