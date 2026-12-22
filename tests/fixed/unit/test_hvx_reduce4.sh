#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/fixed-hvx-reduce4.XXXXXX")
trap 'rm -rf "$out"' EXIT

"$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -O2 -Wall -Wextra -Werror \
    -I"$(wslpath -w "$root/src/common")" \
    "$(wslpath -w "$root/tests/fixed/unit/test_hvx_reduce4.c")" \
    -o "$(wslpath -w "$out/test.elf")"
(cd "$out" && "$tool/hexagon-sim.exe" -mv73 test.elf --) > "$out/sim.txt" 2>&1
grep -q "^HVX reduce4: PASS" "$out/sim.txt"
