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
host_src=benchmark.c; profile=(); route=dynamic_a16_v1; hmx=1; linear_option=; swiglu_hvx=; fixed_t512=; fixed_t512_memory_trace=; fixed_t512_av_prefix=; fixed_t512_av_block_lut=; fixed_t512_av_lut_wide=; fixed_t512_av_zp0=; fixed_t512_av_epilogue_hvx=; fixed_t512_softmax_direct_lookup=; fixed_t512_av_panel=; fixed_t512_proj_precompute=; fixed_t512_proj_integer=; fixed_t512_proj_direct=; fixed_t512_proj_blocks32=; fixed_t512_proj_tile_fuse=; fixed_t512_proj_no_stage=; fixed_t512_proj_blocked_soa=; fixed_t512_proj_pipeline=; fixed_t512_ffn_group=; fixed_t512_parallel_rows=; fixed_t512_input_hvx=; fixed_t512_input_encode_hvx=; fixed_t512_input_dynamic_guard=; fixed_t512_input_parallel=; fixed_t512_proj_cached=; fixed_t512_proj_hvx=; fixed_t512_proj_detail=; fixed_t512_score_lut=; fixed_t512_qk_integer=; fixed_t512_qk_block_lut=; fixed_t512_qk_score_fuse=; fixed_t512_qk_workspace_opt=; fixed_t512_qk_epilogue_opt=; fixed_t512_qk_pipeline=; fixed_t512_swiglu_integer=; fixed_t512_swiglu_parallel=; fixed_t512_swiglu_hvx=; fixed_t512_rms_hvx=; fixed_t512_rms_hvx_sum=; fixed_t512_rms_dynamic_guard=; fixed_t512_rms_opt=; fixed_t512_rms_centered=; fixed_t512_swiglu_opt=; fixed_t512_softmax_opt=; fixed_t512_add_hvx=; fixed_t512_rope_map=; fixed_t512_rope_inplace=; fixed_t512_rope_cos_integer=; fixed_t512_rope_sin_integer=; fixed_t512_rope_add_integer=; fixed_t512_rope_hvx=; fixed_t512_kv_panels=; fixed_hmx_proj=; fixed_perf_burst=; fixed_softmax_lut=; fixed_softmax_max_hvx=; fixed_attention_lut=; fixed_qk_fast=; fixed_qk_unroll4=; fixed_qk_reduce4=; fixed_qk_headpair=; fixed_rope_mul_cache=; fixed_proj_fast=; fixed_softmax_fast=; fixed_softmax_recip_sum=; fixed_qk_prefetch=; fixed_proj_multiplier_cache=; fixed_t512_dump=; fixed_next_dump=
fixed_t512_proj_chunk=; fixed_t512_producer_profile=; fixed_runtime_diagnostics=; fixed_t512_experiment=; fixed_t512_rms_exact_root_once=; fixed_t512_proj_act_parallel=; fixed_t512_proj_weight_dma_sync=; fixed_t512_strict=
for arg in "${@:2}"; do
    case $arg in
        --profile) host_src=profile.c; profile+=(-DDECODER_BLOCK_PROFILE) ;;
        -DDECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS)
            [[ ! $fixed_runtime_diagnostics ]] || usage; fixed_runtime_diagnostics=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT8|-DDECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT|-DDECODER_BLOCK_FIXED_T512_COMMIT_OPT|-DDECODER_BLOCK_FIXED_T512_QK_VTCM_LUT|-DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE|-DDECODER_BLOCK_FIXED_T512_AV_GQA_RESIDENT|-DDECODER_BLOCK_FIXED_T512_RMS_PROFILE)
            [[ " ${profile[*]} " != *" $arg "* ]] || usage; fixed_t512_experiment=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK|-DDECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK)
            [[ " ${profile[*]} " != *" $arg "* ]] || usage; fixed_t512_experiment=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE)
            [[ ! $fixed_t512_rms_exact_root_once ]] || usage; fixed_t512_rms_exact_root_once=1; fixed_t512_experiment=1; profile+=("$arg") ;;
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
        -DDECODER_BLOCK_FIXED_T512_MEMORY_TRACE) [[ ! $fixed_t512_memory_trace ]] || usage; fixed_t512_memory_trace=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_AV_PREFIX) [[ ! $fixed_t512_av_prefix ]] || usage; fixed_t512_av_prefix=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_AV_PANEL) [[ ! $fixed_t512_av_panel ]] || usage; fixed_t512_av_panel=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT) [[ ! $fixed_t512_av_block_lut ]] || usage; fixed_t512_av_block_lut=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_AV_LUT_WIDE) [[ ! $fixed_t512_av_lut_wide ]] || usage; fixed_t512_av_lut_wide=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_AV_ZP0) [[ ! $fixed_t512_av_zp0 ]] || usage; fixed_t512_av_zp0=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_HVX) [[ ! $fixed_t512_av_epilogue_hvx ]] || usage; fixed_t512_av_epilogue_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_SOFTMAX_DIRECT_LOOKUP) [[ ! $fixed_t512_softmax_direct_lookup ]] || usage; fixed_t512_softmax_direct_lookup=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE) [[ ! $fixed_t512_proj_precompute ]] || usage; fixed_t512_proj_precompute=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER) [[ ! $fixed_t512_proj_integer ]] || usage; fixed_t512_proj_integer=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_DIRECT) [[ ! $fixed_t512_proj_direct ]] || usage; fixed_t512_proj_direct=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) [[ ! $fixed_t512_proj_blocks32 ]] || usage; fixed_t512_proj_blocks32=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE) [[ ! $fixed_t512_proj_no_stage ]] || usage; fixed_t512_proj_no_stage=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA) [[ ! $fixed_t512_proj_blocked_soa ]] || usage; fixed_t512_proj_blocked_soa=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE) [[ ! $fixed_t512_proj_pipeline ]] || usage; fixed_t512_proj_pipeline=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS=128|-DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS=256|-DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS=512)
            [[ ! $fixed_t512_proj_chunk ]] || usage; fixed_t512_proj_chunk=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PRODUCER_PROFILE)
            [[ ! $fixed_t512_producer_profile ]] || usage; fixed_t512_producer_profile=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL)
            [[ ! $fixed_t512_proj_act_parallel ]] || usage; fixed_t512_proj_act_parallel=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC)
            [[ ! $fixed_t512_proj_weight_dma_sync ]] || usage; fixed_t512_proj_weight_dma_sync=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_FFN_GROUP=[48]) [[ ! $fixed_t512_ffn_group ]] || usage; fixed_t512_ffn_group=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_INPUT_HVX) [[ ! $fixed_t512_input_hvx ]] || usage; fixed_t512_input_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_INPUT_ENCODE_HVX) [[ ! $fixed_t512_input_encode_hvx ]] || usage; fixed_t512_input_encode_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD) [[ ! $fixed_t512_input_dynamic_guard ]] || usage; fixed_t512_input_dynamic_guard=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL) [[ ! $fixed_t512_input_parallel ]] || usage; fixed_t512_input_parallel=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS) [[ ! $fixed_t512_parallel_rows ]] || usage; fixed_t512_parallel_rows=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED) [[ ! $fixed_t512_proj_cached ]] || usage; fixed_t512_proj_cached=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_HVX) [[ ! $fixed_t512_proj_hvx ]] || usage; fixed_t512_proj_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE) [[ ! $fixed_t512_proj_detail ]] || usage; fixed_t512_proj_detail=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_SCORE_LUT) [[ ! $fixed_t512_score_lut ]] || usage; fixed_t512_score_lut=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT) [[ ! $fixed_t512_qk_block_lut ]] || usage; fixed_t512_qk_block_lut=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE) [[ ! $fixed_t512_qk_score_fuse ]] || usage; fixed_t512_qk_score_fuse=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT) [[ ! $fixed_t512_qk_workspace_opt ]] || usage; fixed_t512_qk_workspace_opt=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_QK_EPILOGUE_OPT) [[ ! $fixed_t512_qk_epilogue_opt ]] || usage; fixed_t512_qk_epilogue_opt=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_QK_PIPELINE) [[ ! $fixed_t512_qk_pipeline ]] || usage; fixed_t512_qk_pipeline=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_QK_INTEGER) [[ ! $fixed_t512_qk_integer ]] || usage; fixed_t512_qk_integer=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER) [[ ! $fixed_t512_swiglu_integer ]] || usage; fixed_t512_swiglu_integer=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL) [[ ! $fixed_t512_swiglu_parallel ]] || usage; fixed_t512_swiglu_parallel=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_SWIGLU_HVX) [[ ! $fixed_t512_swiglu_hvx ]] || usage; fixed_t512_swiglu_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_RMS_HVX) [[ ! $fixed_t512_rms_hvx ]] || usage; fixed_t512_rms_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_RMS_HVX_SUM) [[ ! $fixed_t512_rms_hvx_sum ]] || usage; fixed_t512_rms_hvx_sum=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD) [[ ! $fixed_t512_rms_dynamic_guard ]] || usage; fixed_t512_rms_dynamic_guard=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_RMS_OPT) [[ ! $fixed_t512_rms_opt ]] || usage; fixed_t512_rms_opt=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_RMS_CENTERED) [[ ! $fixed_t512_rms_centered ]] || usage; fixed_t512_rms_centered=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_SWIGLU_OPT) [[ ! $fixed_t512_swiglu_opt ]] || usage; fixed_t512_swiglu_opt=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_SOFTMAX_OPT) [[ ! $fixed_t512_softmax_opt ]] || usage; fixed_t512_softmax_opt=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_ADD_HVX) [[ ! $fixed_t512_add_hvx ]] || usage; fixed_t512_add_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_ROPE_MAP) [[ ! $fixed_t512_rope_map ]] || usage; fixed_t512_rope_map=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_ROPE_INPLACE) [[ ! $fixed_t512_rope_inplace ]] || usage; fixed_t512_rope_inplace=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER) [[ ! $fixed_t512_rope_cos_integer ]] || usage; fixed_t512_rope_cos_integer=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER) [[ ! $fixed_t512_rope_sin_integer ]] || usage; fixed_t512_rope_sin_integer=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_ROPE_ADD_INTEGER) [[ ! $fixed_t512_rope_add_integer ]] || usage; fixed_t512_rope_add_integer=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_ROPE_HVX) [[ ! $fixed_t512_rope_hvx ]] || usage; fixed_t512_rope_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_KV_PANELS) [[ ! $fixed_t512_kv_panels ]] || usage; fixed_t512_kv_panels=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_HMX_PROJ) [[ ! $fixed_hmx_proj ]] || usage; fixed_hmx_proj=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_PERF_BURST) [[ ! $fixed_perf_burst ]] || usage; fixed_perf_burst=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_SOFTMAX_LUT) [[ ! $fixed_softmax_lut ]] || usage; fixed_softmax_lut=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_SOFTMAX_LUT_MAX_HVX) [[ ! $fixed_softmax_max_hvx ]] || usage; fixed_softmax_max_hvx=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT) [[ ! $fixed_attention_lut ]] || usage; fixed_attention_lut=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_QK_FAST_CODE) [[ ! $fixed_qk_fast ]] || usage; fixed_qk_fast=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_QK_UNROLL4) [[ ! $fixed_qk_unroll4 ]] || usage; fixed_qk_unroll4=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_QK_REDUCE4) [[ ! $fixed_qk_reduce4 ]] || usage; fixed_qk_reduce4=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_QK_HEADPAIR) [[ ! $fixed_qk_headpair ]] || usage; fixed_qk_headpair=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_ROPE_MUL_CACHE) [[ ! $fixed_rope_mul_cache ]] || usage; fixed_rope_mul_cache=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_PROJ_FAST_CODE) [[ ! $fixed_proj_fast ]] || usage; fixed_proj_fast=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_PROJ_MULTIPLIER_CACHE) [[ ! $fixed_proj_multiplier_cache ]] || usage; fixed_proj_multiplier_cache=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_SOFTMAX_FAST_CODE) [[ ! $fixed_softmax_fast ]] || usage; fixed_softmax_fast=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_SOFTMAX_RECIP_SUM) [[ ! $fixed_softmax_recip_sum ]] || usage; fixed_softmax_recip_sum=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_QK_PREFETCH) [[ ! $fixed_qk_prefetch ]] || usage; fixed_qk_prefetch=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_T512_STRICT) [[ ! $fixed_t512_strict ]] || usage; fixed_t512_strict=1 ;;
        -DDECODER_BLOCK_FIXED_T512_DUMP=[1-9]|-DDECODER_BLOCK_FIXED_T512_DUMP=1[0-7])
            [[ ! $fixed_t512_dump ]] || usage; fixed_t512_dump=1; profile+=("$arg") ;;
        -DDECODER_BLOCK_FIXED_NEXT_DUMP=[1-9]|-DDECODER_BLOCK_FIXED_NEXT_DUMP=1[0-7])
            [[ ! $fixed_next_dump ]] || usage; fixed_next_dump=1; profile+=("$arg") ;;
        *) usage ;;
    esac
done
[[ ! $fixed_t512_strict || $fixed_t512 ]] || usage
[[ ! $fixed_t512_proj_chunk || $fixed_t512_proj_pipeline ]] || usage
[[ ! $fixed_t512_proj_act_parallel || ($fixed_t512_proj_pipeline && $fixed_t512_parallel_rows) ]] || usage
[[ ! $fixed_t512_proj_weight_dma_sync || ($fixed_t512_proj_pipeline && $fixed_t512_proj_blocks32) ]] || usage
[[ ! $fixed_t512_experiment || $fixed_t512 ]] || usage
[[ ! $fixed_runtime_diagnostics || ($route == qnn_aligned_fixed_a16_v1 && $host_src == profile.c) ]] || usage
[[ ! $fixed_t512_producer_profile || ($fixed_t512_proj_pipeline && $host_src == profile.c) ]] || usage
# The fixed route is its own program; only its explicit switches and attribution timing apply.
[[ $route == dynamic_a16_v1 || ! $linear_option ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_t512 ]] || usage
[[ ! $fixed_t512_memory_trace || ($fixed_t512 && $host_src == profile.c && ! $fixed_t512_dump && ! $fixed_next_dump) ]] || usage
[[ ! $fixed_t512_av_prefix || $fixed_t512 ]] || usage
[[ ! $fixed_t512_av_block_lut || $fixed_t512 ]] || usage
[[ ! $fixed_t512_av_lut_wide || ($fixed_t512 && $fixed_t512_av_block_lut) ]] || usage
[[ ! $fixed_t512_av_zp0 || ($fixed_t512 && $fixed_t512_av_prefix && $fixed_t512_av_block_lut) ]] || usage
[[ ! $fixed_t512_av_epilogue_hvx || ($fixed_t512 && $fixed_t512_av_prefix && $fixed_t512_av_block_lut && $fixed_t512_av_zp0) ]] || usage
[[ ! $fixed_t512_softmax_direct_lookup || $fixed_t512 ]] || usage
[[ ! $fixed_t512_av_panel || $fixed_t512 ]] || usage
[[ ! $fixed_t512_proj_precompute || $fixed_t512 ]] || usage
[[ ! $fixed_t512_proj_integer || $fixed_t512_proj_precompute ]] || usage
[[ ! $fixed_t512_ffn_group || ($fixed_t512 && ! $fixed_t512_dump) ]] || usage
[[ ! $fixed_t512_proj_cached || $fixed_t512_proj_integer ]] || usage
[[ ! $fixed_t512_proj_direct || ($fixed_t512 && $fixed_t512_proj_cached && ! $fixed_t512_proj_hvx && ! $fixed_t512_proj_detail) ]] || usage
[[ ! $fixed_t512_proj_blocks32 || ($fixed_t512 && $fixed_t512_proj_cached && ! $fixed_t512_proj_direct && ! $fixed_t512_proj_detail) ]] || usage
[[ ! $fixed_t512_proj_tile_fuse || ($fixed_t512 && $fixed_t512_proj_blocks32 && $fixed_t512_proj_hvx) ]] || usage
[[ ! $fixed_t512_proj_no_stage || ($fixed_t512 && $fixed_t512_proj_blocks32 && $fixed_t512_proj_hvx && $fixed_t512_parallel_rows && ! $fixed_t512_proj_tile_fuse) ]] || usage
[[ ! $fixed_t512_proj_blocked_soa || ($fixed_t512 && $fixed_t512_proj_no_stage) ]] || usage
[[ ! $fixed_t512_proj_pipeline || ($fixed_t512 && $fixed_t512_proj_blocked_soa) ]] || usage
[[ ! $fixed_t512_parallel_rows || ($fixed_t512_proj_cached && (! $fixed_t512_proj_hvx || $fixed_t512_proj_blocks32) && ! $fixed_t512_proj_detail) ]] || usage
[[ ! $fixed_t512_input_hvx || $fixed_t512 ]] || usage
[[ ! $fixed_t512_input_encode_hvx || ($fixed_t512 && $fixed_t512_input_hvx) ]] || usage
[[ ! $fixed_t512_input_dynamic_guard || ($fixed_t512 && $fixed_t512_input_encode_hvx) ]] || usage
[[ ! $fixed_t512_input_parallel || $fixed_t512_parallel_rows ]] || usage
[[ ! $fixed_t512_proj_hvx || $fixed_t512_proj_cached ]] || usage
[[ ! $fixed_t512_proj_detail || ($fixed_t512_proj_precompute && $host_src == profile.c) ]] || usage
[[ ! $fixed_t512_score_lut || $fixed_t512 ]] || usage
[[ ! $fixed_t512_qk_integer || $fixed_t512 ]] || usage
[[ ! $fixed_t512_qk_block_lut || $fixed_t512_qk_integer ]] || usage
[[ ! $fixed_t512_qk_score_fuse || ($fixed_t512 && $fixed_t512_score_lut && $fixed_t512_qk_block_lut) ]] || usage
[[ ! $fixed_t512_qk_workspace_opt || ($fixed_t512 && $fixed_t512_qk_score_fuse) ]] || usage
[[ ! $fixed_t512_qk_epilogue_opt || ($fixed_t512 && $fixed_t512_qk_workspace_opt) ]] || usage
[[ ! $fixed_t512_qk_pipeline || ($fixed_t512 && $fixed_t512_qk_epilogue_opt && $fixed_t512_proj_pipeline) ]] || usage
[[ ! $fixed_t512_swiglu_integer || $fixed_t512 ]] || usage
[[ ! $fixed_t512_swiglu_parallel || ($fixed_t512_swiglu_integer && $fixed_t512_parallel_rows) ]] || usage
[[ ! $fixed_t512_swiglu_hvx || ($fixed_t512 && $fixed_t512_swiglu_integer) ]] || usage
[[ ! $fixed_t512_rms_hvx || $fixed_t512 ]] || usage
[[ ! $fixed_t512_rms_hvx_sum || ($fixed_t512 && $fixed_t512_rms_hvx) ]] || usage
[[ ! $fixed_t512_rms_dynamic_guard || ($fixed_t512 && $fixed_t512_rms_hvx) ]] || usage
[[ ! $fixed_t512_add_hvx || $fixed_t512 ]] || usage
[[ ! $fixed_t512_rope_map || $fixed_t512 ]] || usage
[[ ! $fixed_t512_rope_inplace || $fixed_t512 ]] || usage
[[ ! $fixed_t512_rope_cos_integer || $fixed_t512_rope_map ]] || usage
[[ ! $fixed_t512_rope_sin_integer || $fixed_t512_rope_map ]] || usage
[[ ! $fixed_t512_rope_add_integer || $fixed_t512_rope_map ]] || usage
[[ ! $fixed_t512_rope_hvx || ($fixed_t512_rope_map && $fixed_t512_rope_cos_integer && $fixed_t512_rope_sin_integer && $fixed_t512_rope_add_integer) ]] || usage
[[ ! $fixed_t512_kv_panels || $fixed_t512_av_prefix ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_hmx_proj ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_perf_burst ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_softmax_lut ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_softmax_max_hvx ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_attention_lut ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_qk_fast ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_qk_unroll4 ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_qk_reduce4 ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_qk_headpair ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_rope_mul_cache ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_proj_fast ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_softmax_fast ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_softmax_recip_sum ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_qk_prefetch ]] || usage
[[ $route == qnn_aligned_fixed_a16_v1 || ! $fixed_proj_multiplier_cache ]] || usage
[[ ! $fixed_proj_multiplier_cache || ! $fixed_hmx_proj ]] || usage
[[ ! $fixed_softmax_fast || $fixed_softmax_lut ]] || usage
[[ ! $fixed_softmax_max_hvx || $fixed_softmax_lut ]] || usage
[[ ! $fixed_softmax_recip_sum || $fixed_softmax_fast ]] || usage
[[ ! $fixed_qk_reduce4 || $fixed_qk_unroll4 ]] || usage
[[ ! $fixed_qk_headpair || $fixed_qk_reduce4 ]] || usage
[[ ! $fixed_hmx_proj || ! $fixed_t512 ]] || usage
[[ $fixed_t512 || (! $fixed_t512_dump && ! $fixed_next_dump) ]] || usage
[[ ! $fixed_t512_dump || ! $fixed_next_dump ]] || usage
if [[ $route == qnn_aligned_fixed_a16_v1 ]]; then
    for option in "${profile[@]}"; do
        case $option in
            -DDECODER_BLOCK_FIXED_T512_MEMORY_TRACE)
                [[ $fixed_t512_memory_trace && $fixed_t512 && $host_src == profile.c ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL)
                [[ $fixed_t512_swiglu_parallel && $fixed_t512_swiglu_integer && $fixed_t512_parallel_rows ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_RMS_HVX)
                [[ $fixed_t512_rms_hvx && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_RMS_HVX_SUM)
                [[ $fixed_t512_rms_hvx_sum && $fixed_t512_rms_hvx && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_ROPE_ADD_INTEGER)
                [[ $fixed_t512_rope_add_integer && $fixed_t512_rope_map && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_ADD_HVX)
                [[ $fixed_t512_add_hvx && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE)
                [[ $fixed_t512_qk_score_fuse && $fixed_t512 && $fixed_t512_score_lut && $fixed_t512_qk_block_lut ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_ROPE_HVX)
                [[ $fixed_t512_rope_hvx && $fixed_t512_rope_map && $fixed_t512_rope_cos_integer && $fixed_t512_rope_sin_integer && $fixed_t512_rope_add_integer && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_HVX)
                [[ $fixed_t512_av_epilogue_hvx && $fixed_t512_av_zp0 && $fixed_t512_av_prefix && $fixed_t512_av_block_lut && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_INPUT_ENCODE_HVX)
                [[ $fixed_t512_input_encode_hvx && $fixed_t512_input_hvx && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_SWIGLU_HVX)
                [[ $fixed_t512_swiglu_hvx && $fixed_t512_swiglu_integer && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT)
                [[ $fixed_t512_qk_workspace_opt && $fixed_t512_qk_score_fuse && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_PROJ_TILE_FUSE)
                [[ $fixed_t512_proj_tile_fuse && $fixed_t512_proj_blocks32 && $fixed_t512_proj_hvx && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE)
                [[ $fixed_t512_proj_no_stage && $fixed_t512_proj_blocks32 && $fixed_t512_proj_hvx && $fixed_t512_parallel_rows && ! $fixed_t512_proj_tile_fuse && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA)
                [[ $fixed_t512_proj_blocked_soa && $fixed_t512_proj_no_stage && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD)
                [[ $fixed_t512_rms_dynamic_guard && $fixed_t512_rms_hvx && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_RMS_OPT)
                [[ $fixed_t512_rms_opt && $fixed_t512_rms_dynamic_guard && $fixed_t512_rms_hvx && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_RMS_CENTERED)
                [[ $fixed_t512_rms_centered && $fixed_t512_rms_opt && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_SWIGLU_OPT)
                [[ $fixed_t512_swiglu_opt && $fixed_t512_swiglu_hvx && $fixed_t512_swiglu_integer && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_SOFTMAX_OPT)
                [[ $fixed_t512_softmax_opt && $fixed_t512_av_panel && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_COMMIT_OPT)
                [[ $fixed_t512 && $fixed_t512_parallel_rows ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_QK_VTCM_LUT)
                [[ $fixed_t512_qk_pipeline && $fixed_t512_qk_block_lut && $fixed_t512_qk_score_fuse && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD)
                [[ $fixed_t512_input_dynamic_guard && $fixed_t512_input_encode_hvx && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_QK_EPILOGUE_OPT)
                [[ $fixed_t512_qk_epilogue_opt && $fixed_t512_qk_workspace_opt && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE)
                [[ $fixed_t512_proj_pipeline && $fixed_t512_proj_blocked_soa && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS=*|-DDECODER_BLOCK_FIXED_T512_PRODUCER_PROFILE|-DDECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL|-DDECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC|-DDECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS) ;;
            -DDECODER_BLOCK_FIXED_T512_QK_PIPELINE)
                [[ $fixed_t512_qk_pipeline && $fixed_t512_qk_epilogue_opt && $fixed_t512_proj_pipeline && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT8)
                [[ $fixed_t512_swiglu_opt && $fixed_t512_swiglu_hvx && $fixed_t512_swiglu_integer && $fixed_t512 && " ${profile[*]} " != *" -DDECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT "* ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT)
                [[ $fixed_t512_swiglu_opt && $fixed_t512_swiglu_hvx && $fixed_t512_swiglu_integer && $fixed_t512_swiglu_parallel && $fixed_t512 && " ${profile[*]} " != *" -DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT8 "* ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE)
                [[ $fixed_t512_swiglu_opt && $fixed_t512_swiglu_parallel && $fixed_t512_parallel_rows && $host_src == profile.c && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_RMS_PROFILE)
                [[ $fixed_t512_rms_opt && ($fixed_t512_rms_hvx_sum || $fixed_t512_rms_exact_root_once) && $fixed_t512_parallel_rows && $host_src == profile.c && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK)
                [[ $fixed_t512_rms_opt && ($fixed_t512_rms_hvx_sum || $fixed_t512_rms_exact_root_once) && $fixed_t512_parallel_rows && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK)
                [[ " ${profile[*]} " == *" -DDECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK "* && $fixed_t512_rms_opt && ($fixed_t512_rms_hvx_sum || $fixed_t512_rms_exact_root_once) && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE)
                [[ " ${profile[*]} " == *" -DDECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK "* && " ${profile[*]} " == *" -DDECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK "* && ! $fixed_t512_rms_hvx_sum && $fixed_t512_rms_opt && $fixed_t512_rms_dynamic_guard && $fixed_t512_rms_hvx && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_AV_GQA_RESIDENT)
                [[ $fixed_t512_av_panel && $fixed_t512_av_prefix && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_SOFTMAX_DIRECT_LOOKUP)
                [[ $fixed_t512_softmax_direct_lookup && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_AV_LUT_WIDE)
                [[ $fixed_t512_av_lut_wide && $fixed_t512_av_block_lut && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_AV_ZP0)
                [[ $fixed_t512_av_zp0 && $fixed_t512_av_prefix && $fixed_t512_av_block_lut && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32)
                [[ $fixed_t512_proj_blocks32 && $fixed_t512_proj_cached && ! $fixed_t512_proj_direct && ! $fixed_t512_proj_detail && $fixed_t512 ]] || usage ;;
            -DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_SVS_PLUS|-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_NOM|-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_TURBO|-DDECODER_BLOCK_DSP_CORNER=HAP_DCVS_VCORNER_MAX)
                [[ ! $fixed_perf_burst ]] || usage ;;
            -DDECODER_BLOCK_QNN_ALIGNED_FIXED_A16|-DDECODER_BLOCK_PROFILE|-DDECODER_BLOCK_FIXED_T512|-DDECODER_BLOCK_FIXED_T512_AV_PREFIX|-DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT|-DDECODER_BLOCK_FIXED_T512_AV_PANEL|-DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE|-DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER|-DDECODER_BLOCK_FIXED_T512_PROJ_DIRECT|-DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32|-DDECODER_BLOCK_FIXED_T512_FFN_GROUP=[48]|-DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS|-DDECODER_BLOCK_FIXED_T512_INPUT_HVX|-DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL|-DDECODER_BLOCK_FIXED_T512_PROJ_CACHED|-DDECODER_BLOCK_FIXED_T512_PROJ_HVX|-DDECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE|-DDECODER_BLOCK_FIXED_T512_SCORE_LUT|-DDECODER_BLOCK_FIXED_T512_QK_INTEGER|-DDECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT|-DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER|-DDECODER_BLOCK_FIXED_T512_ROPE_MAP|-DDECODER_BLOCK_FIXED_T512_ROPE_INPLACE|-DDECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER|-DDECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER|-DDECODER_BLOCK_FIXED_T512_KV_PANELS|-DDECODER_BLOCK_FIXED_HMX_PROJ|-DDECODER_BLOCK_FIXED_PERF_BURST|-DDECODER_BLOCK_FIXED_SOFTMAX_LUT|-DDECODER_BLOCK_FIXED_SOFTMAX_LUT_MAX_HVX|-DDECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT|-DDECODER_BLOCK_FIXED_QK_FAST_CODE|-DDECODER_BLOCK_FIXED_QK_UNROLL4|-DDECODER_BLOCK_FIXED_QK_REDUCE4|-DDECODER_BLOCK_FIXED_QK_HEADPAIR|-DDECODER_BLOCK_FIXED_ROPE_MUL_CACHE|-DDECODER_BLOCK_FIXED_PROJ_FAST_CODE|-DDECODER_BLOCK_FIXED_PROJ_MULTIPLIER_CACHE|-DDECODER_BLOCK_FIXED_SOFTMAX_FAST_CODE|-DDECODER_BLOCK_FIXED_SOFTMAX_RECIP_SUM|-DDECODER_BLOCK_FIXED_QK_PREFETCH|-DDECODER_BLOCK_FIXED_T512_DUMP=*|-DDECODER_BLOCK_FIXED_NEXT_DUMP=*) ;;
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
idl_options=()
[[ $route != qnn_aligned_fixed_a16_v1 ]] || idl_options+=(-D QCS_DECODER_FIXED_SESSION)
"$rpc/qaic/Ubuntu/qaic" "${idl_options[@]}" -I "$sdk/incs" -o "$out" "$common/qcs_decoder_block.idl"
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
        headers+=("$dsp/fixed_prefill.h" "$dsp/fixed_prefill_kernels.h" "$dsp/fixed_prefill_soa.h"
                  "$dsp/fixed_prefill_softmax.h" "$dsp/fixed_prefill_hmx.h")
        flags+=(-DFIXED_PREFILL_SOFTMAX)
        # R16-P1-03: Separate strict fp64 reference stack (-DDECODER_BLOCK_FIXED_T512_STRICT)
        # from default hardware-native qf32 stack, and keep T512_DUMP orthogonal so node dumps
        # sample the actual running optimization stack rather than stripping it.
        if [[ ! $fixed_t512_proj_precompute && ! $fixed_t512_proj_direct && ! $fixed_t512_proj_detail && ! $fixed_t512_rms_exact_root_once && ! $fixed_t512_softmax_direct_lookup && ! $fixed_t512_av_lut_wide ]]; then
            _stack_macros=(
                -DDECODER_BLOCK_FIXED_T512_AV_PREFIX -DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
                -DDECODER_BLOCK_FIXED_T512_AV_PANEL -DDECODER_BLOCK_FIXED_T512_KV_PANELS
                -DDECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE -DDECODER_BLOCK_FIXED_T512_PROJ_INTEGER
                -DDECODER_BLOCK_FIXED_T512_PROJ_CACHED -DDECODER_BLOCK_FIXED_T512_QK_INTEGER
                -DDECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT -DDECODER_BLOCK_FIXED_T512_SCORE_LUT
                -DDECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE -DDECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
                -DDECODER_BLOCK_FIXED_T512_QK_EPILOGUE_OPT -DDECODER_BLOCK_FIXED_T512_QK_PIPELINE
                -DDECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER -DDECODER_BLOCK_FIXED_T512_SWIGLU_HVX
                -DDECODER_BLOCK_FIXED_T512_SWIGLU_OPT -DDECODER_BLOCK_FIXED_T512_ROPE_MAP
                -DDECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER -DDECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER
                -DDECODER_BLOCK_FIXED_T512_ROPE_ADD_INTEGER -DDECODER_BLOCK_FIXED_T512_ROPE_HVX
                -DDECODER_BLOCK_FIXED_T512_PARALLEL_ROWS -DDECODER_BLOCK_FIXED_T512_INPUT_HVX
                -DDECODER_BLOCK_FIXED_T512_INPUT_ENCODE_HVX -DDECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD
                -DDECODER_BLOCK_FIXED_T512_INPUT_PARALLEL -DDECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL
                -DDECODER_BLOCK_FIXED_T512_AV_ZP0 -DDECODER_BLOCK_FIXED_T512_AV_EPILOGUE_HVX
                -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32 -DDECODER_BLOCK_FIXED_T512_PROJ_HVX
                -DDECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE -DDECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA
                -DDECODER_BLOCK_FIXED_T512_PROJ_PIPELINE -DDECODER_BLOCK_FIXED_T512_RMS_HVX
                -DDECODER_BLOCK_FIXED_T512_RMS_HVX_SUM -DDECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD
                -DDECODER_BLOCK_FIXED_T512_RMS_OPT -DDECODER_BLOCK_FIXED_T512_RMS_CENTERED
                -DDECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK -DDECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK
                -DDECODER_BLOCK_FIXED_T512_SOFTMAX_OPT -DDECODER_BLOCK_FIXED_T512_ADD_HVX
                -DDECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS=256
                -DDECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC -DDECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
                -DDECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT -DDECODER_BLOCK_FIXED_T512_QK_VTCM_LUT
                -DDECODER_BLOCK_FIXED_T512_COMMIT_OPT -DDECODER_BLOCK_FIXED_T512_ADD_PARALLEL
            )
            [[ $fixed_t512_dump ]] || _stack_macros+=(-DDECODER_BLOCK_FIXED_T512_FFN_GROUP=4)
            if [[ ! $fixed_t512_strict ]]; then
                _stack_macros+=(
                    -DDECODER_BLOCK_FIXED_T512_SWIGLU_NATIVE_INT
                    -DDECODER_BLOCK_FIXED_T512_RMS_NATIVE_QF32
                    -DDECODER_BLOCK_FIXED_T512_ROPE_NATIVE_QF32
                    -DDECODER_BLOCK_FIXED_T512_SOFTMAX_NATIVE_QF32
                    -DDECODER_BLOCK_FIXED_T512_AV_NATIVE_QF32
                    -DDECODER_BLOCK_FIXED_T512_INPUT_NATIVE_QF32
                )
            fi
            for _m in "${_stack_macros[@]}"; do
                [[ " ${flags[*]} " == *" $_m "* ]] || flags+=("$_m")
            done
        fi
    fi
    if [[ $fixed_hmx_proj && ! $fixed_t512 ]]; then
        sources+=("$dsp/fixed_prefill_hmx.c")
        headers+=("$dsp/fixed_prefill_hmx.h")
    fi
fi
# The dynamic default adds the HexKL micro library, pinned by hash, and one source compiled with -mhmx.
hexkl=/mnt/c/Qualcomm/HEXKL/hexkl-1.0-beta.2/hexkl_addon
hexkl_lib=$hexkl/lib/6.6.0.0/hexagon_toolv19_v73/libhexkl_micro.a
extra=(); libs=()
if [[ $fixed_perf_burst ]]; then extra+=("$sdk/incs/HAP_power.h" "$sdk/incs/remote.h"); fi
if [[ $hmx || $fixed_t512 || $fixed_hmx_proj ]]; then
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
    [[ ! $fixed_t512_memory_trace ]] || host_files+=("$host/fixed_memory_trace.h")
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
    perf_profile=regression_default
    [[ ! $fixed_perf_burst ]] || perf_profile=qnn_burst_vote
    [[ ! $fixed_softmax_lut ]] || perf_profile+='_softmax_lut'
    [[ ! $fixed_softmax_max_hvx ]] || perf_profile+='_softmax_lut_max_hvx'
    [[ ! $fixed_attention_lut ]] || perf_profile+='_attn_scale_mask_lut'
    [[ ! $fixed_qk_fast ]] || perf_profile+='_qk_fast_code'
    [[ ! $fixed_qk_unroll4 ]] || perf_profile+='_qk_unroll4'
    [[ ! $fixed_qk_reduce4 ]] || perf_profile+='_qk_reduce4'
    [[ ! $fixed_qk_headpair ]] || perf_profile+='_qk_headpair'
    [[ ! $fixed_rope_mul_cache ]] || perf_profile+='_rope_mul_cache'
    [[ ! $fixed_proj_fast ]] || perf_profile+='_proj_fast_code'
    [[ ! $fixed_proj_multiplier_cache ]] || perf_profile+='_proj_multiplier_cache'
    [[ ! $fixed_softmax_fast ]] || perf_profile+='_softmax_fast_code'
    [[ ! $fixed_softmax_recip_sum ]] || perf_profile+='_softmax_recip_sum'
    [[ ! $fixed_qk_prefetch ]] || perf_profile+='_qk_prefetch'
    numeric_contract=dynamic_a16_v1
    if [[ $route == qnn_aligned_fixed_a16_v1 ]]; then
        if [[ " ${flags[*]} " == *"NATIVE_QF32"* || " ${flags[*]} " == *"NATIVE_INT"* ]]; then
            numeric_contract=native_qf32_approx
        else
            numeric_contract=strict_fp64_reference
        fi
    fi
    printf 'source_commit %s\nroute %s\nperformance_profile %s\nnumeric_contract %s\nsdk %s\ndsp_flags %s\nhost_flags %s\n' \
        "$(git rev-parse HEAD)" "$route" "$perf_profile" "$numeric_contract" "$sdk" "${flags[*]}" "${host_flags[*]}"
    sha256sum "${sources[@]}" "${headers[@]}" "${extra[@]}" "${host_files[@]}" "$common/qcs_decoder_block.idl" "$root/scripts/build.sh" \
        "$root/tools/common/stack_audit.py" "$root/tools/common/run_device.py" "$root/tools/dynamic/run_profile.py"
    cd "$out"
    sha256sum decoder_block_host libqcs_decoder_block_skel.so qcs_decoder_block_skel.c qcs_decoder_block_stub.c disassembly.txt symbols.txt
} > "$out/build-identity.txt"
