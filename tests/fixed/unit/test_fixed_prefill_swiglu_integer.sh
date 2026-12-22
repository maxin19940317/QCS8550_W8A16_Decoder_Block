#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
reference=${FIXED_T512_REFERENCE:-"$root/build/t512-av-prefix-reference-20261216"}
profile=${FIXED_T512_PROFILE:-"$root/build/task8b-create/input/fixed_t512.bin"}
test -d "$root/build"
out=$(mktemp -d "$root/build/fixed-prefill-swiglu-integer.XXXXXX")
trap 'rm -rf "$out"' EXIT

gcc -std=c11 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror \
    -DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER -DFIXED_PREFILL_SWIGLU_STATS -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_prefill_swiglu_integer.c" -lm -o "$out/test"
if [[ ${1:-} == --synthetic && $# == 1 ]]; then
    "$out/test"
    exit
fi
[[ $# == 0 ]] || { echo "usage: $0 [--synthetic]" >&2; exit 2; }

profile_sha=$(awk '$2 == "source/fixed-t512-profile-20261215.bin" {print $1}' "$root/artifacts/manifest.sha256")
test -n "$profile_sha" && test "$(sha256sum "$profile" | awk '{print $1}')" = "$profile_sha"
PYTHONPATH="$root/tools/fixed" python3 - "$reference" <<'PY'
from pathlib import Path
import sys
from compare_fixed_t512 import validate_reference_tensors
validate_reference_tensors(Path(sys.argv[1]), ("prefill.gate", "prefill.up", "prefill.silu_product"))
PY
mapfile -t encoding < <(PYTHONPATH="$root/tools/fixed" python3 - "$profile" <<'PY'
from pathlib import Path
import sys
from prepare_fixed_inputs import read_profile
p = read_profile(Path(sys.argv[1]).read_bytes())["encodings"]
for name in ("gate", "gate_sigmoid", "silu", "up", "silu_product"):
    scale, offset = p[(2, name)]
    print(repr(scale))
    print(offset)
PY
)
test "${#encoding[@]}" -eq 10
"$out/test" "$reference/prefill.gate.u16" "$reference/prefill.up.u16" \
    "$reference/prefill.silu_product.u16" "${encoding[@]}"
