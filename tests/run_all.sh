#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
mkdir -p "$root/build"
export PYTHONPATH="$root/tools/common:$root/tools/dynamic:$root/tools/fixed:$root/tests${PYTHONPATH:+:$PYTHONPATH}"

python3 -m unittest discover -s tests -p 'test_*.py' -v
bash tests/dynamic/integration/test_call_guard.sh
bash tests/dynamic/unit/test_attention_hvx.sh
bash tests/fixed/integration/test_fixed_service.sh
bash tests/fixed/unit/test_qnn_codec.sh
