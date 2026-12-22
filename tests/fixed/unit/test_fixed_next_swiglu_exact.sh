#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
reference=${FIXED_T512_NEXT_REFERENCE:-"$root/build/task-8e-next-reference"}
profile=${FIXED_T512_PROFILE:-"$root/build/task-8b-device-sidecar/input/fixed_t512.bin"}
out=$(mktemp -d "$root/build/fixed-next-swiglu-exact.XXXXXX")
trap 'rm -rf "$out"' EXIT

test -f "$reference/identity.json" && test -f "$reference/next.gate.u16" \
    && test -f "$reference/next.up.u16" && test -f "$reference/next.silu_product.u16" && test -f "$profile"
profile_sha=$(awk '$2 == "source/fixed-t512-profile-20261215.bin" {print $1}' "$root/artifacts/manifest.sha256")
test -n "$profile_sha" && test "$(sha256sum "$profile" | awk '{print $1}')" = "$profile_sha"
PYTHONPATH="$root/tools/fixed" python3 - "$reference" <<'PY_CHECK'
from pathlib import Path
import sys
from compare_fixed_t512 import validate_reference_tensors
validate_reference_tensors(Path(sys.argv[1]), ("next.gate", "next.up", "next.silu_product"))
PY_CHECK
mapfile -t encoding < <(PYTHONPATH="$root/tools/common:$root/tools/dynamic:$root/tools/fixed" python3 - "$profile" <<'PY'
from pathlib import Path
import sys
from prepare_fixed_inputs import read_profile
p = read_profile(Path(sys.argv[1]).read_bytes())["encodings"]
for name in ("gate", "gate_sigmoid", "silu", "up", "silu_product"):
    scale, offset = p[(0, name)]
    print(repr(scale)); print(offset)
PY
)
test ${#encoding[@]} -eq 10

build_and_run() {
    local label=$1; shift
    gcc -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror "$@" -I"$root/src/fixed/dsp" \
        "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
        "$root/tests/fixed/unit/test_fixed_next_swiglu_exact.c" -lm -o "$out/$label"
    "$out/$label" "$reference/next.gate.u16" "$reference/next.up.u16" \
        "$reference/next.silu_product.u16" "${encoding[@]}"
}

build_and_run exact >"$out/exact.txt"
grep -q '^SILU_TABLE mismatched=0 count=65536 first=0$' "$out/exact.txt"
grep -q '^NEXT_SWIGLU mismatched=0 count=4864 first=0 expected=0 actual=0 max=0$' "$out/exact.txt"
cat "$out/exact.txt"

expect_mutation() {
    local label=$1; shift
    if build_and_run "$label" "$@" >"$out/$label.txt" 2>&1; then
        echo "$label survived" >&2
        exit 1
    fi
    cat "$out/$label.txt"
}

expect_mutation table-fp32 -DFIXED_SILU_TABLE_FP32_MUTATION
expect_mutation swiglu-fp32 -DFIXED_SWIGLU_FP32_MUTATION
expect_mutation combined-fp32 -DFIXED_SILU_TABLE_FP32_MUTATION -DFIXED_SWIGLU_FP32_MUTATION
grep -q '^SILU_TABLE mismatched=90 count=65536 first=2216$' "$out/table-fp32.txt"
grep -q '^NEXT_SWIGLU mismatched=0 count=4864 first=0 expected=0 actual=0 max=0$' "$out/table-fp32.txt"
grep -q '^SILU_TABLE mismatched=0 count=65536 first=0$' "$out/swiglu-fp32.txt"
grep -q '^NEXT_SWIGLU mismatched=4 count=4864 first=358 expected=22915 actual=22916 max=1$' "$out/swiglu-fp32.txt"
grep -q '^SILU_TABLE mismatched=90 count=65536 first=2216$' "$out/combined-fp32.txt"
grep -q '^NEXT_SWIGLU mismatched=4 count=4864 first=358 expected=22915 actual=22916 max=1$' "$out/combined-fp32.txt"
