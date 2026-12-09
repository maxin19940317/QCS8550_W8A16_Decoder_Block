#!/usr/bin/env bash
# Host test of the fixed-route RPC service (needs the SDK headers and qaic), and the block transaction
# test on hexagon-sim.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
out=$root/build/test_fixed
mkdir -p "$out"
python3 "$root/tests/integration/fixed_images.py" "$out"
"$sdk/ipc/fastrpc/qaic/Ubuntu/qaic" -I "$sdk/incs" -o "$out" "$root/src/rpc/qcs_decoder_block.idl"
gcc -std=gnu99 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/src/dsp" -I"$out" \
    -isystem "$sdk/incs" -isystem "$sdk/incs/stddef" "$root/src/rpc/service_fixed.c" \
    "$root/src/dsp/fixed/fixed_block.c" "$root/src/dsp/fixed/fixed_kernels.c" \
    "$root/tests/integration/test_fixed_service.c" -lm -o "$out/service"
"$out/service" "$out/fixed_weights.bin" "$out/fixed_c512.bin"

"$tool/hexagon-clang.exe" -mv73 -O2 -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize \
    -std=gnu99 -Wall -Wextra -Werror -I"$(wslpath -w "$root/src/dsp")" \
    "$(wslpath -w "$root/src/dsp/fixed/fixed_block.c")" "$(wslpath -w "$root/src/dsp/fixed/fixed_kernels.c")" \
    "$(wslpath -w "$root/tests/unit/test_fixed_block.c")" -lm -o "$(wslpath -w "$out/block.elf")"
# The simulator does not forward the program status, so the summary line decides.
(cd "$out" && "$tool/hexagon-sim.exe" -mv73 block.elf -- fixed_weights.bin fixed_c512.bin fixed_c4096.bin) \
    > "$out/block.txt" 2>&1
cat "$out/block.txt"
grep -q "^fixed block: PASS" "$out/block.txt"
