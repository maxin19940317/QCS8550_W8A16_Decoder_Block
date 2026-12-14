#!/usr/bin/env bash
# Build and run the exact HVX tail test on hexagon-sim: it must equal the scalar FP32 tail bit for bit,
# and each negative-check variant of the shared exact multiply must be caught.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
out=$root/build/test_scale_exact
mkdir -p "$out"

build_and_run() {  # 名称 额外编译参数...
    local name=$1
    shift
    "$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -O2 -fno-fast-math -ffp-contract=off \
        -fno-vectorize -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror "$@" \
        -I"$(wslpath -w "$root/src/dynamic/dsp")" -I"$(wslpath -w "$root/src/common")" \
        "$(wslpath -w "$root/src/dynamic/dsp/scale_output.c")" \
        "$(wslpath -w "$root/tests/dynamic/unit/test_scale_output_exact.c")" \
        -lm -o "$(wslpath -w "$out/$name.elf")"
    "$tool/hexagon-sim.exe" -mv73 "$(wslpath -w "$out/$name.elf")" > "$out/$name.txt" 2>&1 || true
    cat "$out/$name.txt"
}

build_and_run exact
grep -q "^scale_exact cases=[0-9]* failed=0" "$out/exact.txt"
for variant in 1 2 3; do
    build_and_run "mut$variant" "-DQNT_EXACT_MUT=$variant"
    grep -q "^scale_exact cases=[0-9]* failed=[1-9]" "$out/mut$variant.txt"
done
echo "SCALE_EXACT_SIM PASS"
