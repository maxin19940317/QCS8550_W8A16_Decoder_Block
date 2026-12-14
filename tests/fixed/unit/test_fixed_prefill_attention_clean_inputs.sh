#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
FIXED_T512_TRIAL=/definitely/missing-trial \
FIXED_T512_HIDDEN=/definitely/missing-hidden.f32 \
    bash "$root/tests/fixed/unit/test_fixed_prefill_attention.sh"
