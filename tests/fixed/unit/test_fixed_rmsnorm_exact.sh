#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
sidecar=${FIXED_T512_SIDECAR:-"$root/build/task-8b-device-sidecar"}
reference_root=${FIXED_T512_RMS_REFERENCE:-"$root/build/task-8e-next-reference"}
profile=$sidecar/input/fixed_t512.bin
hidden=$sidecar/input/hidden_short.f32
reference=$reference_root/prefill.rms1.u16
identity=$reference_root/identity.json
old_device=$sidecar/device/nodes/01-rms1/raw/rep0.prefill.rms1.u16
old_device_sha=cd7fcda2d8ed41eda727768db46d29c712f43744247aba3ecaf2341bc7f0d58e
out=$(mktemp -d "$root/build/fixed-rmsnorm-exact.XXXXXX")
trap 'rm -rf "$out"' EXIT

test -f "$profile" && test -f "$hidden" && test -f "$reference" && test -f "$identity"
test -f "$old_device" && test "$(sha256sum "$old_device" | awk '{print $1}')" = "$old_device_sha"
hidden_sha=$(awk '$2 == "hidden_short.f32" {print $1}' "$root/artifacts/manifest.sha256")
test -n "$hidden_sha" && test "$(sha256sum "$hidden" | awk '{print $1}')" = "$hidden_sha"
profile_sha=$(awk '$2 == "fixed/fixed_t512.bin" {print $1}' "$sidecar/input/profile.sha256")
test -n "$profile_sha" && test "$(sha256sum "$profile" | awk '{print $1}')" = "$profile_sha"
python3 - "$identity" "$reference" "$hidden_sha" "$root/artifacts/manifest.sha256" \
    "$root/tools/fixed/run_qnn_prefill_candidate.py" <<'PY'
import hashlib, json, pathlib, sys
identity = json.loads(pathlib.Path(sys.argv[1]).read_text())
reference = pathlib.Path(sys.argv[2]).read_bytes()
def require(condition, reason):
    if not condition:
        raise SystemExit(reason)
require(identity["scope"] == "fixed_t512_cpu_exact_code_gate_v1", "reference scope mismatch")
require(identity["source"]["inputs"]["hidden_short.f32"] == sys.argv[3], "hidden identity mismatch")
require(identity["source"]["manifest_sha256"] == hashlib.sha256(pathlib.Path(sys.argv[4]).read_bytes()).hexdigest(),
        "manifest identity mismatch")
require(identity["source"]["reference_source_sha256"] == hashlib.sha256(pathlib.Path(sys.argv[5]).read_bytes()).hexdigest(),
        "reference source identity mismatch")
require(identity["tensors"]["prefill.rms1"]["sha256"] == hashlib.sha256(reference).hexdigest(),
        "RMS1 reference identity mismatch")
PY

gcc -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/src/fixed/dsp" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_rmsnorm_exact.c" -lm -o "$out/test"
"$out/test" "$profile" "$hidden" "$reference"

gcc -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -DFIXED_RMSNORM_MUTATION=1 \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_rmsnorm_exact.c" -lm -o "$out/mutation"
if "$out/mutation" "$profile" "$hidden" "$reference" "$out/fp32.u16" \
        >"$out/mutation.txt" 2>&1; then
    echo "FP32 RMSNorm mutation survived" >&2
    exit 1
fi
grep -q 'mismatched=445 count=458752 .*first=907 expected=27889 actual=27890' "$out/mutation.txt"
echo 'FIXED_RMSNORM_MUTATION PASS (FP32 near-half caught at index 907)'

gcc -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -DFIXED_RMSNORM_INPUT_MUTATION=1 \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_rmsnorm_exact.c" -lm -o "$out/input-mutation"
if "$out/input-mutation" "$profile" "$hidden" "$reference" "$out/input-span.u16" \
        >"$out/input-mutation.txt" 2>&1; then
    echo "FP64 input-span mutation survived" >&2
    exit 1
fi
grep -q 'mismatched=556 count=458752 .*first=4736 expected=28041 actual=28336' "$out/input-mutation.txt"
echo 'FIXED_RMSNORM_INPUT_MUTATION PASS (FP64 span caught at index 4736)'

gcc -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror \
    -DFIXED_RMSNORM_MUTATION=1 -DFIXED_RMSNORM_INPUT_MUTATION=1 \
    -I"$root/src/fixed/dsp" "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/tests/fixed/unit/test_fixed_rmsnorm_exact.c" -lm -o "$out/combined-mutation"
if "$out/combined-mutation" "$profile" "$hidden" "$reference" "$out/combined.u16" \
        >"$out/combined-mutation.txt" 2>&1; then
    echo "combined input-span and FP32 RMSNorm mutation survived" >&2
    exit 1
fi
grep -q 'mismatched=983 count=458752 .*first=907 expected=27889 actual=27890' "$out/combined-mutation.txt"
test "$(sha256sum "$out/combined.u16" | awk '{print $1}')" = "$old_device_sha"
cmp -s "$out/combined.u16" "$old_device"
python3 - "$reference" "$out/input-span.u16" "$out/fp32.u16" "$out/combined.u16" <<'PY'
from array import array
from pathlib import Path
import sys

def codes(path):
    values = array("H")
    values.frombytes(Path(path).read_bytes())
    if sys.byteorder != "little":
        values.byteswap()
    return values

reference, span, fp32, combined = (codes(path) for path in sys.argv[1:])
require = lambda condition, reason: condition or (_ for _ in ()).throw(SystemExit(reason))
require(len(reference) == len(span) == len(fp32) == len(combined) == 458752, "RMS code count mismatch")
span_diff = tuple(actual != expected for actual, expected in zip(span, reference))
fp32_diff = tuple(actual != expected for actual, expected in zip(fp32, reference))
combined_diff = tuple(actual != expected for actual, expected in zip(combined, reference))
require(sum(span_diff) == 556, "input-span mutation count mismatch")
require(sum(fp32_diff) == 445, "FP32 RMS mutation count mismatch")
require(sum(a and b for a, b in zip(span_diff, fp32_diff)) == 21, "single-mutation intersection mismatch")
require(sum(a or b for a, b in zip(span_diff, fp32_diff)) == 980, "single-mutation union mismatch")
require(sum(combined_diff) == 983, "combined mutation count mismatch")
require(next(i for i, differs in enumerate(combined_diff) if differs) == 907,
        "combined mutation first index mismatch")
PY
echo 'FIXED_RMSNORM_MUTATION_SETS PASS (span=556 fp32=445 intersection=21 union=980)'
echo 'FIXED_RMSNORM_COMBINED_MUTATION PASS (983 codes, first 907, old device SHA bound)'
