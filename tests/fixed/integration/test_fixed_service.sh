#!/usr/bin/env bash
# Host test of the fixed-route RPC service (needs the SDK headers and qaic), and the block transaction
# test on hexagon-sim.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd -P)
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
out=$(mktemp -d "$root/build/test-fixed-service.XXXXXX")
echo "fixed service evidence: $out"
python3 "$root/tests/fixed/integration/fixed_images.py" "$out"
"$sdk/ipc/fastrpc/qaic/Ubuntu/qaic" -D QCS_DECODER_FIXED_SESSION -I "$sdk/incs" -o "$out" "$root/src/common/qcs_decoder_block.idl"
# Keep the standalone fixed arithmetic driver in the same compile regression as the RPC route.
gcc -std=gnu99 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/src/fixed/dsp" -I"$root/src/common" \
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_block.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/tools/fixed/fixed_host.c" -lm -o "$out/fixed_host"
gcc -std=gnu99 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/src/fixed/dsp" -I"$root/src/common" -I"$out" \
    -isystem "$sdk/incs" -isystem "$sdk/incs/stddef" "$root/src/fixed/rpc/service_fixed.c" \
    "$root/src/fixed/dsp/fixed_block.c" "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/tests/fixed/integration/test_fixed_service.c" -lm -o "$out/service"
"$out/service" "$out/fixed_weights.bin" "$out/fixed_c512.bin"
gcc -std=gnu99 -O2 -ffp-contract=off -Wall -Wextra -Werror -DDECODER_BLOCK_FIXED_PERF_BURST \
    -I"$root/src/fixed/dsp" -I"$root/src/common" -I"$out" \
    -isystem "$sdk/incs" -isystem "$sdk/incs/stddef" "$root/src/fixed/rpc/service_fixed.c" \
    "$root/src/fixed/dsp/fixed_block.c" "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/tests/fixed/integration/test_fixed_service.c" -lm -o "$out/service-burst"
"$out/service-burst" "$out/fixed_weights.bin" "$out/fixed_c512.bin"

gcc -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/src/fixed/host" -I"$root/src/common" -I"$out" \
    -isystem "$sdk/incs" -isystem "$sdk/incs/stddef" \
    "$root/tests/fixed/integration/test_fixed_call.c" -o "$out/fixed-call"
"$out/fixed-call"
gcc -std=gnu11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
    -I"$root/src/fixed/host" -I"$root/src/common" -I"$out" \
    -isystem "$sdk/incs" -isystem "$sdk/incs/stddef" \
    "$root/tests/fixed/integration/test_fixed_read_kv_call.c" -o "$out/read-kv-call"
ASAN_OPTIONS=detect_leaks=1 "$out/read-kv-call"

# The host program linked straight to the service: both scenes end to end, without a device.
gcc -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -Werror -I"$root/src/fixed/dsp" -I"$root/src/common" -I"$root/src/fixed/host" -I"$out" \
    -isystem "$sdk/incs" -isystem "$sdk/incs/stddef" "$root/src/fixed/host/fixed.c" "$root/src/fixed/rpc/service_fixed.c" \
    "$root/src/fixed/dsp/fixed_block.c" "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/tests/fixed/integration/fixed_loopback.c" -lm -o "$out/host"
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

gcc -std=gnu11 -O2 -ffp-contract=off -Wall -Wextra -Werror \
    -DDECODER_BLOCK_FIXED_PERF_BURST -DDECODER_BLOCK_FIXED_SOFTMAX_LUT \
    -DDECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT -DDECODER_BLOCK_FIXED_QK_FAST_CODE \
    -DDECODER_BLOCK_FIXED_QK_UNROLL4 -DDECODER_BLOCK_FIXED_QK_REDUCE4 \
    -DDECODER_BLOCK_FIXED_QK_HEADPAIR \
    -DDECODER_BLOCK_FIXED_PROJ_FAST_CODE \
    -DDECODER_BLOCK_FIXED_PROJ_MULTIPLIER_CACHE \
    -DDECODER_BLOCK_FIXED_SOFTMAX_FAST_CODE -DDECODER_BLOCK_FIXED_SOFTMAX_RECIP_SUM \
    -DDECODER_BLOCK_FIXED_QK_PREFETCH \
    -I"$root/src/fixed/dsp" -I"$root/src/common" -I"$root/src/fixed/host" -I"$out" \
    -isystem "$sdk/incs" -isystem "$sdk/incs/stddef" "$root/src/fixed/host/fixed.c" "$root/src/fixed/rpc/service_fixed.c" \
    "$root/src/fixed/dsp/fixed_block.c" "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/tests/fixed/integration/fixed_loopback.c" -lm -o "$out/host-burst"
rm -rf "$out/run-burst"
mkdir -p "$out/run-burst/short" "$out/run-burst/long"
cp "$out/run/hidden_short.f32" "$out/run/hidden_long.f32" "$out/run/fixed_weights.bin" \
    "$out/run/fixed_c512.bin" "$out/run/fixed_c4096.bin" "$out/run-burst/"
cp "$out/run/fixed_prefix_k.u16" "$out/run/fixed_prefix_v.u16" "$out/run-burst/"
for scene in short long; do
    (cd "$out/run-burst/$scene" && "$out/host-burst" "$scene" smoke 2> console.txt) || {
        cat "$out/run-burst/$scene/console.txt"; exit 1;
    }
done
echo "fixed burst + attention/softmax fast-code host: PASS"

common_t512=(-std=gnu11 -O1 -g -ffp-contract=off -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L
    -DDECODER_BLOCK_FIXED_T512 -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_FAKE_PIPELINE -DFIXED_PREFILL_SOFTMAX
    -I"$root/src/fixed/dsp" -I"$root/src/common" -I"$root/src/fixed/host" -I"$out"
    -isystem "$sdk/incs" -isystem "$sdk/incs/stddef")
t512_sources=("$root/src/fixed/rpc/service_fixed.c" "$root/src/fixed/dsp/fixed_block.c"
    "$root/src/fixed/dsp/fixed_prefill.c" "$root/src/fixed/dsp/fixed_prefill_hmx.c"
    "$root/src/fixed/dsp/fixed_prefill_kernels.c" "$root/src/fixed/dsp/fixed_prefill_softmax.c"
    "$root/src/fixed/dsp/fixed_kernels.c" "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c")
gcc "${common_t512[@]}" "${t512_sources[@]}" "$root/tests/fixed/integration/test_fixed_service.c" -lm -o "$out/service-t512"
"$out/service-t512" "$out/fixed_weights.bin" "$out/fixed_t512.bin"

gcc "${common_t512[@]}" "$root/src/fixed/host/fixed.c" "${t512_sources[@]}" \
    "$root/tests/fixed/integration/fixed_loopback.c" -lm -o "$out/host-t512"
mkdir -p "$out/run/prefill"
python3 - "$out/run" <<'PY'
import sys
from pathlib import Path
run = Path(sys.argv[1])
(run / "hidden_next.f32").write_bytes(bytes(896 * 4))
PY
cp "$out/fixed_t512.bin" "$out/run/"
(cd "$out/run/prefill" && "$out/host-t512" prefill smoke 2> console.txt) || {
    cat "$out/run/prefill/console.txt"; exit 1;
}
test "$(stat -c %s "$out/run/prefill/rep0.prefill.hidden_out.u16")" = $((512 * 896 * 2))
test "$(stat -c %s "$out/run/prefill/rep0.prefill.k.u16")" = $((512 * 128 * 2))
test "$(stat -c %s "$out/run/prefill/rep0.next.hidden_out.u16")" = $((896 * 2))
test "$(stat -c %s "$out/run/prefill/rep0.next.k.u16")" = $((128 * 2))
test "$(wc -l < "$out/run/prefill/steps.tsv")" = 3
grep -q $'^measured\t0\t0\t512\t' "$out/run/prefill/steps.tsv"
grep -q $'^measured\t0\t512\t1\t' "$out/run/prefill/steps.tsv"
echo "fixed T512 host: PASS"

gcc "${common_t512[@]}" -I"$root/tests/fixed/integration" -DDECODER_BLOCK_PROFILE \
    "$root/src/fixed/host/fixed.c" "${t512_sources[@]}" \
    "$root/tests/fixed/integration/fixed_loopback.c" -lm -o "$out/host-t512-profile"
mkdir -p "$out/run/prefill-profile"
(cd "$out/run/prefill-profile" && "$out/host-t512-profile" prefill smoke 2> console.txt) || {
    cat "$out/run/prefill-profile/console.txt"; exit 1;
}
python3 - "$out/run/prefill-profile/profile.tsv" <<'PY'
import csv
import sys
with open(sys.argv[1]) as source:
    rows = list(csv.DictReader(source, delimiter="\t"))
assert len(rows) == 1 and rows[0]["rep"] == "0" and rows[0]["L"] == "0"
assert int(rows[0]["COMMIT"]) > 0
assert all(int(value) >= 0 for key, value in rows[0].items() if key not in ("rep", "L"))
PY
echo "fixed T512 profile host: PASS"

"$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -O2 -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize \
    -DDECODER_BLOCK_FIXED_QK_UNROLL4 -DDECODER_BLOCK_FIXED_QK_REDUCE4 \
    -DDECODER_BLOCK_FIXED_QK_HEADPAIR -DDECODER_BLOCK_FIXED_PROJ_FAST_CODE \
    -DDECODER_BLOCK_FIXED_PROJ_MULTIPLIER_CACHE \
    -std=gnu99 -Wall -Wextra -Werror -I"$(wslpath -w "$root/src/fixed/dsp")" -I"$(wslpath -w "$root/src/common")" \
    "$(wslpath -w "$root/src/fixed/dsp/fixed_block.c")" "$(wslpath -w "$root/src/fixed/dsp/fixed_kernels.c")" \
    "$(wslpath -w "$root/src/fixed/dsp/fixed_project.c")" "$(wslpath -w "$root/src/fixed/dsp/fixed_attention.c")" \
    "$(wslpath -w "$root/src/common/linear_hvx.c")" \
    "$(wslpath -w "$root/tests/fixed/unit/test_fixed_block.c")" -lm -o "$(wslpath -w "$out/block.elf")"
# The simulator does not forward the program status, so the summary line decides.
(cd "$out" && "$tool/hexagon-sim.exe" -mv73 block.elf -- fixed_weights.bin fixed_c512.bin fixed_c4096.bin) \
    > "$out/block.txt" 2>&1
cat "$out/block.txt"
grep -q "^fixed block: PASS" "$out/block.txt"

"$tool/hexagon-clang.exe" -mv73 -mhvx -mhvx-length=128B -O2 -fno-fast-math -ffp-contract=off -fno-vectorize -fno-slp-vectorize \
    -std=gnu99 -Wall -Wextra -Werror -DDECODER_BLOCK_FIXED_SOFTMAX_LUT \
    -DDECODER_BLOCK_FIXED_SOFTMAX_LUT_MAX_HVX \
    -I"$(wslpath -w "$root/src/fixed/dsp")" -I"$(wslpath -w "$root/src/common")" \
    "$(wslpath -w "$root/src/fixed/dsp/fixed_kernels.c")" \
    "$(wslpath -w "$root/tests/fixed/unit/test_fixed_softmax_max_hvx.c")" -lm \
    -o "$(wslpath -w "$out/softmax-max.elf")"
(cd "$out" && "$tool/hexagon-sim.exe" -mv73 softmax-max.elf --) > "$out/softmax-max.txt" 2>&1
cat "$out/softmax-max.txt"
grep -q "^fixed softmax max HVX: PASS" "$out/softmax-max.txt"

gcc -std=gnu99 -O1 -g -ffp-contract=off -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200112L \
    -DDECODER_BLOCK_FIXED_T512 -DFIXED_PREFILL_HMX_FAKE -DFIXED_PREFILL_TEST_HOOKS \
    -DFIXED_PREFILL_FAKE_PIPELINE -DFIXED_PREFILL_SOFTMAX \
    -I"$root/src/fixed/dsp" -I"$root/src/common" \
    "$root/src/fixed/dsp/fixed_block.c" "$root/src/fixed/dsp/fixed_prefill.c" \
    "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_softmax.c" "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/tests/fixed/unit/test_fixed_block.c" -lm -o "$out/block-t512"
"$out/block-t512" "$out/fixed_weights.bin" "$out/fixed_c512.bin" "$out/fixed_c4096.bin" \
    "$out/fixed_t512.bin" "$out/fixed_t512_graph1_and_2.bin"

gcc "${common_t512[@]}" -DFIXED_PREFILL_TEST_HOOKS -DDECODER_BLOCK_FIXED_T512_SCORE_LUT \
    -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER \
    -DDECODER_BLOCK_FIXED_T512_QK_INTEGER -DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER \
    -DDECODER_BLOCK_FIXED_T512_ROPE_MAP -DDECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER \
    -DDECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED \
    -DDECODER_BLOCK_FIXED_T512_PROJ_HVX \
    "$root/src/fixed/dsp/fixed_block.c" "$root/src/fixed/dsp/fixed_prefill.c" \
    "$root/src/fixed/dsp/fixed_prefill_hmx.c" "$root/src/fixed/dsp/fixed_prefill_kernels.c" \
    "$root/src/fixed/dsp/fixed_prefill_softmax.c" "$root/src/fixed/dsp/fixed_kernels.c" \
    "$root/src/fixed/dsp/fixed_project.c" "$root/src/fixed/dsp/fixed_attention.c" \
    "$root/tests/fixed/unit/test_fixed_block.c" -lm -o "$out/block-t512-score-lut"
"$out/block-t512-score-lut" "$out/fixed_weights.bin" "$out/fixed_c512.bin" "$out/fixed_c4096.bin" \
    "$out/fixed_t512.bin" "$out/fixed_t512_graph1_and_2.bin"

for dump_id in 1 7 12 13 14 15 16 17; do
    gcc "${common_t512[@]}" -DFIXED_PREFILL_TEST_HOOKS -DDECODER_BLOCK_FIXED_NEXT_DUMP=$dump_id \
        "${t512_sources[@]}" "$root/tests/fixed/unit/test_fixed_next_dump_atomic.c" \
        -lm -o "$out/next-dump-atomic-$dump_id"
    "$out/next-dump-atomic-$dump_id" "$out/fixed_weights.bin" "$out/fixed_t512.bin"
done
