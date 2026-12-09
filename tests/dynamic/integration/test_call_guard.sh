#!/usr/bin/env bash
# Build and run the staging-commit test with a stubbed FastRPC header.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
out=$root/build/test_call_guard
mkdir -p "$out"
cat > "$out/qcs_decoder_block.h" <<'H'
typedef unsigned long long remote_handle64;
int qcs_decoder_block_run(remote_handle64, int, int, const unsigned char *, int, unsigned char *, int,
                 unsigned char *, int);
H
gcc -std=c11 -O2 -Wall -Wextra -Werror -I"$out" -I"$root/src/dynamic/host" -I"$root/src/dynamic/dsp" -I"$root/src/common" \
    "$root/tests/dynamic/integration/test_call_guard.c" -lm -o "$out/test"
"$out/test"
