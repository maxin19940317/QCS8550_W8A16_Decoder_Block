#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$(mktemp -d "$root/build/fixed-host-input.XXXXXX")
trap 'rm -rf "$out"' EXIT
common=(-std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/src/fixed/dsp"
        "$root/src/fixed/dsp/fixed_kernels.c" "$root/tests/fixed/unit/test_fixed_host_input.c" -lm)
gcc "${common[@]}" -o "$out/exact"
"$out/exact"
gcc -DFIXED_HOST_INPUT_MUTATION=1 "${common[@]}" -o "$out/mutation"
"$out/mutation"
