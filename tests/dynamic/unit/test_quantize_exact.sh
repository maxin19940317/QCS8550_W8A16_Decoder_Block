#!/usr/bin/env bash
# Build and run the exact HVX quantizer test on hexagon-sim: it must equal the scalar path bit for bit.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
out=$root/build/test_quant_exact
mkdir -p "$out"

build_and_run() {  # 名称 额外编译参数...
    local name=$1
    shift
    "$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -O2 -fno-fast-math -ffp-contract=off \
        -fno-vectorize -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror "$@" \
        -I"$(wslpath -w "$root/src/dynamic/dsp")" -I"$(wslpath -w "$root/src/common")" \
        "$(wslpath -w "$root/src/dynamic/dsp/quantize_amax.c")" \
        "$(wslpath -w "$root/src/dynamic/dsp/quantize_values.c")" \
        "$(wslpath -w "$root/tests/dynamic/unit/test_quantize_exact.c")" \
        -lm -o "$(wslpath -w "$out/$name.elf")"
    "$tool/hexagon-sim.exe" -mv73 "$(wslpath -w "$out/$name.elf")" > "$out/$name.txt" 2>&1 || true
    cat "$out/$name.txt"
}

build_and_run exact
grep -q "^quant_exact cases=[0-9]* failed=0" "$out/exact.txt"
# The mutants must be caught, otherwise the corpus does not cover the rounding rules.
build_and_run mut1 -DQNT_EXACT_MUT=1
grep -q "^quant_exact cases=[0-9]* failed=[1-9]" "$out/mut1.txt"
build_and_run mut2 -DQNT_EXACT_MUT=2
grep -q "^quant_exact cases=[0-9]* failed=[1-9]" "$out/mut2.txt"
echo "QUANT_EXACT_SIM PASS"
