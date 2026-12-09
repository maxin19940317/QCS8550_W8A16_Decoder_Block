#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
mkdir -p "$root/build"
export PYTHONPATH="$root/tools:$root/tests${PYTHONPATH:+:$PYTHONPATH}"

python3 -m unittest discover -s tests -p 'test_*.py' -v
bash tests/integration/test_call_guard.sh
bash tests/unit/test_attention_hvx.sh
bash tests/integration/test_fixed_service.sh
bash tests/unit/test_qnn_codec.sh
