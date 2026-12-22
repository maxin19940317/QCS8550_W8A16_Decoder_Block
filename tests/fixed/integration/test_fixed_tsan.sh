#!/usr/bin/env bash
# 独立 Host TSan 入口；TSAN_CC 是单个编译器路径，TSAN_OUT 必须不存在。
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd -P)
cc=${TSAN_CC:-/usr/bin/clang-9}
sdk=${HEXAGON_SDK_ROOT:-/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0}
if [[ -n ${TSAN_OUT+x} ]]; then
    [[ -n $TSAN_OUT ]] || { echo 'BLOCKED: empty TSAN_OUT' >&2; exit 2; }
    mkdir -- "$TSAN_OUT" || { echo 'BLOCKED: TSAN_OUT must not exist' >&2; exit 2; }
    out=$(cd "$TSAN_OUT" && pwd -P)
else
    mkdir -p "$repo/build"
    out=$(mktemp -d "$repo/build/fixed-tsan.XXXXXX")
fi
echo "TSan evidence: $out"
exec > >(tee "$out/commands.log") 2>&1
trap 'rc=$?; if (( rc != 0 )); then printf "FAIL/BLOCKED exit=%s; evidence=%s\n" "$rc" "$out"; fi; printf "%s\n" "$rc" > "$out/exit-status.txt"' EXIT
set -x
cc=$(command -v "$cc")
cc=$(readlink -f "$cc")
sdk=$(cd "$sdk" && pwd -P)
qaic=$sdk/ipc/fastrpc/qaic/Ubuntu/qaic
test -x "$cc"
test -x "$qaic"
date -u --iso-8601=seconds
uname -a
"$cc" --version
git -C "$repo" rev-parse HEAD > "$out/git-head.txt"
git -C "$repo" status --short --branch > "$out/git-status.txt"
mkdir "$out/snapshot" "$out/bin" "$out/generated"
root=$out/snapshot
cd "$repo"
find src tests/fixed -type f -print0 | sort -z | xargs -0 sha256sum > "$out/source-before.sha256"
cp -a --parents src tests/fixed "$root/"
find src tests/fixed -type f -print0 | sort -z | xargs -0 sha256sum > "$out/source-after.sha256"
cmp "$out/source-before.sha256" "$out/source-after.sha256"
cd "$root"
sha256sum -c "$out/source-before.sha256" > "$out/source-pretest-verify.log"
cd "$out"
resource=$("$cc" -print-resource-dir)
sha256sum "$cc" "$qaic" "$resource/lib/linux/libclang_rt.tsan-x86_64.a" > toolchain.sha256
# 不继承调用者的 suppressions、忽略策略或退出码配置。
export TSAN_OPTIONS=halt_on_error=1:exitcode=66
common=(-O1 -g -Wall -Wextra -Werror -fsanitize=thread -fno-omit-frame-pointer -pthread)
"$cc" -std=c11 "${common[@]}" "$root/tests/fixed/integration/test_fixed_tsan_health.c" -o bin/health
race_status=0
timeout 30 bin/health race > health-race.log 2>&1 || race_status=$?
echo "health-race exit=$race_status (expected 66)"
test "$race_status" = 66
grep -q 'WARNING: ThreadSanitizer: data race' health-race.log
timeout 30 bin/health mutex > health-mutex.log 2>&1
grep -qx 'HEALTH_COMPLETED value=20000 mode=mutex' health-mutex.log
check_clean() {
    if grep -E 'WARNING: ThreadSanitizer|FATAL: ThreadSanitizer|runtime error' "$1"; then
        echo "FAIL: sanitizer diagnostic in $1"
        return 1
    fi
}
check_clean health-mutex.log
flags=(-DDECODER_BLOCK_FIXED_T512 -DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
    -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER
    -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    -DDECODER_BLOCK_FIXED_T512_PROJ_HVX -DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE
    -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA -DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
    -DFIXED_PREFILL_SOFTMAX -DFIXED_PREFILL_HMX_FAKE)
sources=()
for name in fixed_prefill fixed_prefill_kernels fixed_prefill_softmax fixed_project fixed_attention fixed_kernels fixed_prefill_hmx; do
    sources+=("$root/src/fixed/dsp/$name.c")
done
for chunk in 128 256 512; do
    "$cc" -std=c11 "${common[@]}" -D_POSIX_C_SOURCE=200112L "${flags[@]}" \
        -DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS="$chunk" -ffunction-sections -fdata-sections \
        -I"$root/src/common" -I"$root/src/fixed/dsp" "${sources[@]}" \
        "$root/tests/fixed/unit/test_fixed_prefill_pipeline.c" \
        -Wl,--gc-sections -lm -o "bin/pipeline-$chunk"
    timeout 180 "bin/pipeline-$chunk" > "pipeline-$chunk.log" 2>&1
    grep -qx 'FIXED_PREFILL_PIPELINE_UNIT PASS' "pipeline-$chunk.log"
    check_clean "pipeline-$chunk.log"
    echo "pipeline-$chunk EXIT=0 PASS"
done
"$qaic" -D QCS_DECODER_FIXED_SESSION -I "$sdk/incs" -o "$out/generated" "$root/src/common/qcs_decoder_block.idl"
for variant in burst corner max owner profile; do
    extra=(-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_TURBO)
    case "$variant" in
        burst) extra=(-DDECODER_BLOCK_FIXED_PERF_BURST);;
        max) extra=(-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_MAX);;
        owner) extra+=(-DFIXED_SESSION_TEST_THREAD);;
        profile) extra+=(-DDECODER_BLOCK_PROFILE -I"$root/tests/fixed/integration");;
    esac
    "$cc" -std=gnu99 "${common[@]}" "${extra[@]}" \
        -I"$root/src/common" -I"$root/src/fixed/dsp" -I"$out/generated" \
        -isystem "$sdk/incs" -isystem "$sdk/incs/stddef" \
        "$root/src/fixed/rpc/service_fixed.c" "$root/tests/fixed/integration/test_fixed_lifecycle.c" \
        -o "bin/lifecycle-$variant"
    timeout 180 "bin/lifecycle-$variant" "$out/lifecycle-$variant-report.txt" > "lifecycle-$variant.log" 2>&1
    grep -q '^FIXED_LIFECYCLE PASS' "lifecycle-$variant.log"
    check_clean "lifecycle-$variant.log"
    echo "lifecycle-$variant EXIT=0 PASS"
done
(cd "$root" && sha256sum -c "$out/source-before.sha256") > source-posttest-verify.log
sha256sum bin/* generated/* > binaries-generated.sha256
sha256sum health-*.log pipeline-*.log lifecycle-*.log lifecycle-*-report.txt source-*.sha256 toolchain.sha256 binaries-generated.sha256 > evidence.sha256
echo 'FIXED_HOST_TSAN PASS (Host only; HMX/HAP test doubles)'
