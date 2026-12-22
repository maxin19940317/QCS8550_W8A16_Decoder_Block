#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
mkdir -p "$root/build"
export PYTHONPATH="$root/tools/common:$root/tools/dynamic:$root/tools/fixed:$root/tests${PYTHONPATH:+:$PYTHONPATH}"

python3 -m unittest discover -s tests -p 'test_*.py' -v
bash tests/dynamic/integration/test_call_guard.sh
bash tests/dynamic/unit/test_attention_hvx.sh
bash tests/dynamic/unit/test_quantize_exact.sh
bash tests/dynamic/unit/test_scale_output_exact.sh
bash tests/dynamic/unit/test_residual_exact.sh
bash tests/dynamic/unit/test_rope_par.sh
bash tests/dynamic/unit/test_swiglu_hvx.sh
bash tests/dynamic/unit/test_softmax_hvx_host.sh
bash tests/fixed/integration/test_fixed_service.sh
rm -rf build/test-fixed-t512-sim-contract
bash tests/fixed/integration/test_fixed_t512_sim.sh --contract-only build/test-fixed-t512-sim-contract
bash tests/fixed/unit/test_fixed_prefill_kernels.sh
bash tests/fixed/unit/test_fixed_prefill_swiglu_integer.sh --synthetic
bash tests/fixed/unit/test_fixed_decode_hmx.sh
bash tests/fixed/unit/test_fixed_softmax_lut.sh
bash tests/fixed/unit/test_fixed_attention_lut.sh
bash tests/fixed/unit/test_fixed_qk_fast_code.sh
bash tests/fixed/unit/test_fixed_proj_multiplier_cache.sh
bash tests/fixed/unit/test_hvx_reduce4.sh
bash tests/fixed/unit/test_fixed_prefill_attention_clean_inputs.sh
bash tests/fixed/unit/test_fixed_host_input.sh
bash tests/fixed/unit/test_fixed_mul_codes.sh
bash tests/fixed/unit/test_qnn_codec.sh
