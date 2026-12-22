#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec python3 "$root/tests/fixed/probes/rpc_lifecycle/build_host.py" "$@"
