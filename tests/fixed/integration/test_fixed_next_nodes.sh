#!/usr/bin/env bash
# Compare the six position-512 tail dumps against the manifest-bound CPU reference.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
[[ $# == 5 ]] || { echo "usage: $0 REFERENCE WEIGHTS PROFILE HIDDEN_NEXT NEW_OUTPUT_DIR" >&2; exit 2; }
reference=$(realpath "$1")
out=$(realpath -m "$5")
case "$out" in "$root"/build/*) ;; *) exit 2 ;; esac
nodes=(rms2 gate up silu_product down hidden_out)
PYTHONPATH="$root/tools/fixed:$root/tools/common" python3 - "$root" "$reference" "$2" "$3" "$4" "${nodes[@]}" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
from compare_fixed_t512 import validate_reference_tensors
from verify_bundle import manifest_entries

root, reference, weights, profile, hidden = map(Path, sys.argv[1:6])
manifest = manifest_entries(root / "artifacts/manifest.sha256")
for path, name in ((weights, "fixed/fixed_weights.bin"), (profile, "source/fixed-t512-profile-20261215.bin"), (hidden, "hidden_next.f32")):
    if sha256(path.read_bytes()).hexdigest() != manifest[name]:
        raise SystemExit("input SHA-256 mismatch: " + name)
validate_reference_tensors(reference, ("final.prefill.k", "final.prefill.v",
                                       *("next." + n for n in sys.argv[6:])))
PY
mkdir "$out"
dsp="$root/src/fixed/dsp"
sources=("$dsp/fixed_block.c" "$dsp/fixed_prefill.c" "$dsp/fixed_prefill_hmx.c"
         "$dsp/fixed_prefill_kernels.c" "$dsp/fixed_prefill_softmax.c" "$dsp/fixed_kernels.c"
         "$dsp/fixed_project.c" "$dsp/fixed_attention.c")
for i in "${!nodes[@]}"; do
    node=${nodes[i]}
    gcc -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -Werror \
        -DDECODER_BLOCK_FIXED_T512 -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_SOFTMAX \
        -DDECODER_BLOCK_FIXED_NEXT_DUMP=$((12 + i)) -I"$dsp" -I"$root/src/common" \
        "${sources[@]}" "$root/tests/fixed/integration/fixed_next_diag.c" -lm -o "$out/$node"
    "$out/$node" "$out" "$2" "$3" "$4" "$reference/final.prefill.k.u16" "$reference/final.prefill.v.u16"
    cmp "$out/rep0.next.$node.u16" "$reference/next.$node.u16"
done
