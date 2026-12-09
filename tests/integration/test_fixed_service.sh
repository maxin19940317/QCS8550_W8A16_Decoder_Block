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
    "$root/src/dsp/fixed/fixed_block.c" "$root/src/dsp/fixed/fixed_kernels.c" "$root/src/dsp/fixed/fixed_project.c" "$root/src/dsp/fixed/fixed_attention.c" \
    "$root/tests/integration/test_fixed_service.c" -lm -o "$out/service"
"$out/service" "$out/fixed_weights.bin" "$out/fixed_c512.bin"

# The host program linked straight to the service: both scenes end to end, without a device.
gcc -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/src/dsp" -I"$root/src/host" -I"$out" \
    -isystem "$sdk/incs" -isystem "$sdk/incs/stddef" "$root/src/host/fixed.c" "$root/src/rpc/service_fixed.c" \
    "$root/src/dsp/fixed/fixed_block.c" "$root/src/dsp/fixed/fixed_kernels.c" "$root/src/dsp/fixed/fixed_project.c" "$root/src/dsp/fixed/fixed_attention.c" \
    "$root/tests/integration/fixed_loopback.c" -lm -o "$out/host"
rm -rf "$out/run"
mkdir -p "$out/run/short" "$out/run/long"
python3 - "$out/run" <<'PY'
import sys
from pathlib import Path
run = Path(sys.argv[1])
(run / "hidden_short.f32").write_bytes(bytes(512 * 896 * 4))
(run / "hidden_long.f32").write_bytes(bytes(4096 * 896 * 4))
for side in "kv":
    (run / ("fixed_prefix_%s.u16" % side)).write_bytes(b"\x00\x80" * (3968 * 128))
PY
cp "$out"/fixed_weights.bin "$out"/fixed_c512.bin "$out"/fixed_c4096.bin "$out/run/"
for scene in short long; do
    (cd "$out/run/$scene" && "$out/host" "$scene" smoke 2> console.txt) || { cat "$out/run/$scene/console.txt"; exit 1; }
done
test "$(stat -c %s "$out/run/short/rep0.hidden_out.u16")" = $((512 * 896 * 2))
test "$(stat -c %s "$out/run/long/rep0.k.u16")" = $((128 * 128 * 2))
test "$(wc -l < "$out/run/long/steps.tsv")" = 129
echo "fixed host: PASS"

"$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -O2 -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize \
    -std=gnu99 -Wall -Wextra -Werror -I"$(wslpath -w "$root/src/dsp")" \
    "$(wslpath -w "$root/src/dsp/fixed/fixed_block.c")" "$(wslpath -w "$root/src/dsp/fixed/fixed_kernels.c")" \
    "$(wslpath -w "$root/src/dsp/fixed/fixed_project.c")" "$(wslpath -w "$root/src/dsp/fixed/fixed_attention.c")" \
    "$(wslpath -w "$root/src/dsp/linear_hvx.c")" \
    "$(wslpath -w "$root/tests/unit/test_fixed_block.c")" -lm -o "$(wslpath -w "$out/block.elf")"
# The simulator does not forward the program status, so the summary line decides.
(cd "$out" && "$tool/hexagon-sim.exe" -mv73 block.elf -- fixed_weights.bin fixed_c512.bin fixed_c4096.bin) \
    > "$out/block.txt" 2>&1
cat "$out/block.txt"
grep -q "^fixed block: PASS" "$out/block.txt"
