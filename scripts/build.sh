#!/usr/bin/env bash
# Build the decoder block FastRPC pair and save its complete build identity.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
usage() {
    echo 'usage: bash scripts/build.sh NEW_BUILD_DIRECTORY [--profile] [-DDECODER_BLOCK_*...]' >&2
    exit 2
}
[[ $# -ge 1 ]] || usage
# --profile pairs the segment-timing DSP build with the attribution host.
host_src=benchmark.c; profile=(); route=dynamic_a16_v1; hmx=1; linear_option=; swiglu_hvx=; fixed_t512=; fixed_t512_input_hvx=; fixed_t512_input_parallel=; fixed_t512_dump=; fixed_next_dump=
for arg in "${@:2}"; do
    case $arg in
        --profile) host_src=profile.c; profile+=(-DDECODER_BLOCK_PROFILE) ;;
        -DDECODER_BLOCK_HMX) [[ $linear_option != hvx ]] || usage; linear_option=hmx ;;
        -DDECODER_BLOCK_LINEAR_HVX) [[ $linear_option != hmx ]] || usage; linear_option=hvx; hmx=; profile+=("$arg") ;;
        -DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_SVS_PLUS|-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_NOM|-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_TURBO|-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_MAX) profile+=("$arg") ;;
        -DDECODER_BLOCK_ATTN_FORCE_SCALAR|-DDECODER_BLOCK_ATTN_NO_PREFETCH|-DDECODER_BLOCK_ATTN_HVX|-DDECODER_BLOCK_ATTN_PREFETCH|-DDECODER_BLOCK_ATTN_AB|-DDECODER_BLOCK_ATTN_AUDIT) profile+=("$arg") ;;
        -DDECODER_BLOCK_ATTN_WORKERS=[14]|-DDECODER_BLOCK_ATTN_PARALLEL_ROWS=1|-DDECODER_BLOCK_ATTN_PARALLEL_ROWS=64|-DDECODER_BLOCK_ATTN_PARALLEL_ROWS=256|-DDECODER_BLOCK_ATTN_PARALLEL_ROWS=1024) profile+=("$arg") ;;
        -DDECODER_BLOCK_MT_AB|-DDECODER_BLOCK_GATE_UP_WORKERS=[124]|-DDECODER_BLOCK_DOWN_WORKERS=[124]) profile+=("$arg") ;;
        -DDECODER_BLOCK_MT_COMBO_GU=[24]|-DDECODER_BLOCK_MT_COMBO_DN=[24]) profile+=("$arg") ;;
        -DDECODER_BLOCK_FFN_WORKERS=1|-DDECODER_BLOCK_FFN_WORKERS=4|-DDECODER_BLOCK_FFN_DECODE|-DDECODER_BLOCK_FF_AB|-DDECODER_BLOCK_FF_AUDIT) profile+=("$arg") ;;
        -DDECODER_BLOCK_PF_AB|-DDECODER_BLOCK_PREFILL_BLOCK=1|-DDECODER_BLOCK_PREFILL_BLOCK=8|-DDECODER_BLOCK_PREFILL_BLOCK=32) profile+=("$arg") ;;
        -DDECODER_BLOCK_QNT_EXACT) profile+=("$arg") ;;
        -DDECODER_BLOCK_TAIL_EXACT) profile+=("$arg") ;;
        -DDECODER_BLOCK_RES_EXACT) profile+=("$arg") ;;
        -DDECODER_BLOCK_T512_ATTN_AB|-DDECODER_BLOCK_T512_ATTN_BATCH=[1234]) profile+=("$arg") ;;
        -DDECODER_BLOCK_T512_NORM_AB|-DDECODER_BLOCK_T512_ATTN_RECIP) profile+=("$arg") ;;
        -DDECODER_BLOCK_T512_QK16_AB|-DDECODER_BLOCK_T512_QK16_HMX|-DDECODER_BLOCK_T512_AV16_SCALAR|-DDECODER_BLOCK_T512_AV16_HMX) profile+=("$arg") ;;
        -DDECODER_BLOCK_T512_AV16_TIMING|-DDECODER_BLOCK_T512_AV16_P16_HVX|-DDECODER_BLOCK_T512_AV16_FUSED_P16|-DDECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL) profile+=("$arg") ;;
        -DDECODER_BLOCK_T512_SWIGLU_AB|-DDECODER_BLOCK_T512_SWIGLU_HVX) swiglu_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FFN_HMX_TILE_FUSION) swiglu_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_T512_SWIGLU_RECIP) profile+=("$arg") ;;
        -DDECODER_BLOCK_T512_SOFTMAX_HVX) swiglu_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_T512_PROJ_AB|-DDECODER_BLOCK_T512_PREFILL_64|-DDECODER_BLOCK_T512_PROJ_OPT=[12]|-DDECODER_BLOCK_T512_PREP|-DDECODER_BLOCK_T512_ROPE_PAR) profile+=("$arg") ;;
        -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16) route=qnn_aligned_fixed_a16_v1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512) [[ ! $fixed_t512 ]] || usage; fixed_t512=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_INPUT_HVX) [[ ! $fixed_t512_input_hvx ]] || usage; fixed_t512_input_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL) [[ ! $fixed_t512_input_parallel ]] || usage; fixed_t512_input_parallel=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_DUMP=[1-9]|-DDECODER_BLOCK_FIXED_T512_DUMP=1[0-7])
            [[ ! $fixed_t512_dump ]] || usage; fixed_t512_dump=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_NEXT_DUMP=[1-9]|-DDECODER_BLOCK_FIXED_NEXT_DUMP=1[0-7])
            [[ ! $fixed_next_dump ]] || usage; fixed_next_dump=1; profile+=("$arg") ;;
        *) usage ;;
    esac
done
# The fixed route is its own program: no other switch applies to it.
# Only the attribution timing may be added to it.
[[ $route == dynamic_a16_v1 || ! $linear_option ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_t512 ]] || usage
[[ $fixed_t512 || (! $fixed_t512_dump && ! $fixed_next_dump) ]] || usage
[[ ! $fixed_t512_dump || ! $fixed_next_dump ]] || usage
[[ ! $fixed_t512_input_hvx || $fixed_t512 ]] || usage
[[ ! $fixed_t512_input_parallel || $fixed_t512 ]] || usage
if [[ $route == qnn_aligned_fixed_a16_v1 ]]; then
    for option in "${profile[@]}"; do
        case $option in
            -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16|-DDECODER_BLOCK_PROFILE|-DDECODER_BLOCK_FIXED_T512|-DDECODER_BLOCK_FIXED_T512_INPUT_HVX|-DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL|-DDECODER_BLOCK_FIXED_T512_DUMP=*|-DDECODER_BLOCK_FIXED_NEXT_DUMP=*) ;;
            *) usage ;;
        esac
    done
fi
out=$(realpath -m "$1")
[[ "$out" == "$root"/build/* ]] || { echo 'output must be under build/' >&2; exit 2; }
mkdir -p "$(dirname "$out")"
mkdir "$out"
common=$root/src/common
# Each route has its own source tree; only the block API, the HVX dot and the IDL are shared.
if [[ $route == dynamic_a16_v1 ]]; then routedir=dynamic; else routedir=fixed; fi
[[ $route == dynamic_a16_v1 ]] || hmx=
dsp=$root/src/$routedir/dsp
host=$root/src/$routedir/host
rpc_src=$root/src/$routedir/rpc
sdk=/mnt/c/Qualcomm/Hexagon_SDK/6.6.0.0
tool=$sdk/tools/HEXAGON_Tools/19.0.07/Tools/bin
rpc=$sdk/ipc/fastrpc
ndk=$sdk/tools/android-ndk-r25c/toolchains/llvm/prebuilt/windows-x86_64/bin/clang.exe
win() { wslpath -w "$1"; }
opt=(-mcpu=hexagonv73 -mhvx -mhvx-length=128B -O2 -fPIC -fno-fast-math -ffp-contract=off)
flags=("${opt[@]}" -fno-vectorize -fno-slp-vectorize -std=gnu99 -Wall -Wextra -Werror "${profile[@]}")
includes=("-I$(win "$out")" "-I$(win "$common")" "-I$(win "$dsp")" "-I$(win "$host")"
          "-I$(win "$sdk/incs")" "-I$(win "$sdk/incs/stddef")"
          "-I$(win "$sdk/rtos/qurt/computev73/include")" "-I$(win "$sdk/rtos/qurt/computev73/include/qurt")")
[[ ! $swiglu_hvx ]] || includes+=("-I$(win "$sdk/libs/qhl_hvx/inc")")
"$rpc/qaic/Ubuntu/qaic" -I "$sdk/incs" -o "$out" "$common/qcs_decoder_block.idl"
if [[ $route == dynamic_a16_v1 ]]; then
    sources=("$dsp/decoder_block.c" "$rpc_src/service.c" "$common/linear_hvx.c"
             "$dsp/quantize_amax.c" "$dsp/quantize_values.c" "$dsp/scale_output.c")
    headers=("$common/"{decoder_block.h,linear_hvx.h} "$dsp/"{attention_hvx.h,attention_split.h,ffn_parallel.h,prefill_prepare.h,worker_pool.h,linear_hmx.h,kernels.h,exact_fp32.h,swiglu_hvx.h,softmax_hvx.h})
else
    sources=("$rpc_src/service_fixed.c" "$dsp/fixed_block.c" "$dsp/fixed_kernels.c"
             "$dsp/fixed_project.c" "$dsp/fixed_attention.c" "$common/linear_hvx.c")
    headers=("$common/decoder_block.h" "$common/linear_hvx.h" "$dsp/"{fixed_attention.h,fixed_block.h,fixed_kernels.h,fixed_profile.h,fixed_project.h})
    flags+=(-DFIXED_THREADS)  # Not a host switch: only the DSP has the worker threads.
    if [[ $fixed_t512 ]]; then
        sources+=("$dsp/fixed_prefill.c" "$dsp/fixed_prefill_kernels.c"
                  "$dsp/fixed_prefill_softmax.c" "$dsp/fixed_prefill_hmx.c")
        headers+=("$dsp/fixed_prefill.h" "$dsp/fixed_prefill_kernels.h"
                  "$dsp/fixed_prefill_softmax.h" "$dsp/fixed_prefill_hmx.h")
        flags+=(-DFIXED_PREFILL_SOFTMAX)
    fi
fi
# The dynamic default adds the HexKL micro library, pinned by hash, and one source compiled with -mhmx.
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
hexkl_lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
extra=(); libs=()
if [[ $hmx || $fixed_t512 ]]; then
    sha256sum --quiet -c - <<SUMS
ca3dc5b2a68c78eb96a1316877847ac194a45d319d59cd98d19301f57da9e14c  $hexkl/include/hexkl_micro.h
e7ffdccc39cb313b923f3ebd548407c99e546ec9dec798f590502e79ed1d3262  $hexkl_lib
SUMS
    extra+=("$hexkl/include/hexkl_micro.h" "$hexkl_lib")
    libs+=("$(win "$hexkl_lib")")
    [[ ! $hmx ]] || sources+=("$dsp/linear_hmx.c")
fi
if [[ $swiglu_hvx ]]; then
    qh_hvx=$sdk/libs/qhl_hvx/prebuilt/hexagon_toolv19_v73/libqhmath_hvx.a
    qh=$sdk/libs/qhl/prebuilt/hexagon_toolv19_v73/libqhmath.a
    sha256sum --quiet -c - <<SUMS
1372502c7373173ba5d1e7ed604b35df03011aa5846250c65fc58e0a01d7eb9c  $sdk/libs/qhl_hvx/inc/qhmath_hvx/qhmath_hvx.h
7d2395e46d0f54d2b614296922ad1c6de20d0321b1255a889e97468b3b3525ef  $qh_hvx
528742f61525a7ab62fd60c9af4ea811cf5843ee36a9a4bbc1f1f5b8c3e7a6fb  $qh
SUMS
    extra+=("$sdk/libs/qhl_hvx/inc/qhmath_hvx/qhmath_hvx.h" "$qh_hvx" "$qh")
    libs+=("$(win "$qh_hvx")" "$(win "$qh")")
fi
objects=()
for file in "${sources[@]}"; do
    name=$(basename "$file" .c)
    objects+=("$(win "$out/$name.o")")
    only=()
    [[ $name != linear_hmx && $name != fixed_prefill_hmx ]] || only=(-mhmx "-I$(win "$hexkl/include")")
    "$tool/hexagon-clang.exe" "${flags[@]}" "${only[@]}" "${includes[@]}" -c "$(win "$file")" -o "${objects[-1]}"
done
skel=$(win "$out/skel.o")
"$tool/hexagon-clang.exe" "${opt[@]}" "${includes[@]}" -w -c "$(win "$out/qcs_decoder_block_skel.c")" -o "$skel"
"$tool/hexagon-clang.exe" -mcpu=hexagonv73 -shared -fPIC -Wl,-Bsymbolic -Wl,--no-threads \
    "${objects[@]}" "$skel" "${libs[@]}" -lc -lm -o "$(win "$out/libqcs_decoder_block_skel.so")"
readelf --dyn-syms --wide "$out/libqcs_decoder_block_skel.so" > "$out/symbols.txt"
awk '$7 != "UND" { defined[$8] = 1 }
     END { exit !(defined["qcs_decoder_block_open"] && defined["qcs_decoder_block_close"] &&
                  defined["qcs_decoder_block_run"] && defined["qcs_decoder_block_read_dump"] &&
                  defined["qcs_decoder_block_skel_handle_invoke"]) }' "$out/symbols.txt"
if [[ $route == dynamic_a16_v1 ]]; then
    host_files=("$host/call_guard.h" "$host/$host_src")
else
    host_src=fixed.c
    host_files=("$host/fixed_call.h" "$host/$host_src")
fi
host_flags=(--target=aarch64-linux-android26 -O2 -std=c11 -Wall -Wextra -Werror -ffp-contract=off "${profile[@]}"
            "-I$(win "$out")" "-I$(win "$host")" "-I$(win "$dsp")" "-I$(win "$common")"
            "-isystem$(win "$sdk/incs")" "-isystem$(win "$sdk/incs/stddef")")
"$ndk" "${host_flags[@]}" -c "$(win "$host/$host_src")" -o "$(win "$out/host.o")"
"$ndk" "${host_flags[@]}" -w -c "$(win "$out/qcs_decoder_block_stub.c")" -o "$(win "$out/stub.o")"
"$ndk" --target=aarch64-linux-android26 "$(win "$out/host.o")" "$(win "$out/stub.o")" \
    "$(win "$rpc/remote/ship/android_aarch64/libcdsprpc.so")" -ldl -lm -o "$(win "$out/decoder_block_host")"
"$tool/hexagon-llvm-objdump.exe" -d "$(win "$out/libqcs_decoder_block_skel.so")" > "$out/disassembly.txt"
# Rejects a skel whose deepest call chain exceeds the stack budget.
python3 "$root/tools/common/stack_audit.py" "$out/disassembly.txt" | tee "$out/stack-audit.txt"
# Worker threads have their own, smaller stacks.
for worker in decoder_block_worker_main fixed_worker_main; do
    if grep -q "<$worker>:" "$out/disassembly.txt"; then
        python3 "$root/tools/common/stack_audit.py" "$out/disassembly.txt" "$worker" 4096 | tee -a "$out/stack-audit.txt"
    fi
done
{
    printf 'source_commit %s\nroute %s\nperformance_profile regression_default\nsdk %s\ndsp_flags %s\nhost_flags %s\n' \
        "$(git rev-parse HEAD)" "$route" "$sdk" "${flags[*]}" "${host_flags[*]}"
    sha256sum "${sources[@]}" "${headers[@]}" "${extra[@]}" "${host_files[@]}" "$common/qcs_decoder_block.idl" "$root/scripts/build.sh" \
        "$root/tools/common/stack_audit.py" "$root/tools/common/run_device.py" "$root/tools/dynamic/run_profile.py"
    cd "$out"
    sha256sum decoder_block_host libqcs_decoder_block_skel.so qcs_decoder_block_skel.c qcs_decoder_block_stub.c disassembly.txt symbols.txt
} > "$out/build-identity.txt"
