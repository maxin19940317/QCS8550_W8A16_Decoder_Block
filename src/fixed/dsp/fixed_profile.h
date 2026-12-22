// Segment wall ticks and summed attention worker ticks, for attribution builds only.
// Without DECODER_BLOCK_PROFILE every hook compiles to nothing. The globals serve one session at a time.
#ifndef DECODER_BLOCK_FIXED_PROFILE_H
#define DECODER_BLOCK_FIXED_PROFILE_H

// Order of the ticks; they fill the DECODER_BLOCK_SEGMENTS slots of the response from the front.
// T512 uses exclusive wall laps: PREP=RMS, ATTENTION=QKV bias, MIDDLE=encode/residual/check,
// BIAS_ROPE=RoPE, and the four *_WORK attention fields are wall (not worker) ticks.
// ROPE_SWAP_WORK, ROPE_SIGN_MUL_WORK and ROPE_COS_MUL_WORK are nested QK HMX API,
// readback API and code-domain work respectively, not additional exclusive intervals.
// In T512, QKV_BIAS_WORK and ROPE_WORK are nested projection HMX and requantization
// wall intervals respectively, not additional exclusive intervals.
// With T512_PROJ_DETAIL_PROFILE, QKV_BIAS_WORK, ROPE_SIN_MUL_WORK and ROPE_ADD_WORK
// instead measure preparation, element calculation and staging copy within ROPE_WORK.
// The FIXED_T512_* fields are nested diagnostics within MIDDLE or AV_WORK.
#ifdef DECODER_BLOCK_FIXED_T512
#define FIXED_T512_SEGMENTS(X) \
    X(INPUT_CHECK) X(INPUT_ENCODE) X(RESIDUAL1_WORK) X(RESIDUAL2_WORK) \
    X(AV_PACK_WORK) X(AV_HMX_WORK) X(AV_READBACK_WORK) X(AV_REQUANT_WORK)
#else
#define FIXED_T512_SEGMENTS(X)
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PRODUCER_PROFILE
#if !defined(DECODER_BLOCK_PROFILE) || !defined(DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE)
#error "producer diagnostics require profile and projection pipeline"
#endif
// Nested producer wall intervals; readback may include completion wait.
#define FIXED_PRODUCER_SEGMENTS(X) \
    X(PROJ_ACT_PACK) X(PROJ_WEIGHT_COPY) X(PROJ_HMX_MM) X(PROJ_READBACK) X(PROJ_MERGE)
#define PROJ_MEASURE_START(name) FIXED_MEASURE_START(name)
#define PROJ_MEASURE_END(segment, name) FIXED_MEASURE_END(segment, name)
#else
#define FIXED_PRODUCER_SEGMENTS(X)
#define PROJ_MEASURE_START(name) do { } while (0)
#define PROJ_MEASURE_END(segment, name) do { } while (0)
#endif
#define FIXED_SEGMENTS(X) \
    X(PREP) X(PROJECT) X(BIAS_ROPE) X(KV_CONVERT) X(ATTENTION) X(MIDDLE) X(SWIGLU) X(COMMIT) \
    X(QKV_BIAS_WORK) X(ROPE_WORK) X(ROPE_SWAP_WORK) X(ROPE_SIGN_MUL_WORK) X(ROPE_COS_MUL_WORK) \
    X(ROPE_SIN_MUL_WORK) X(ROPE_ADD_WORK) \
    X(QK_WORK) X(SCALE_MASK_WORK) X(SOFTMAX_WORK) X(AV_WORK) FIXED_T512_SEGMENTS(X) FIXED_PRODUCER_SEGMENTS(X)
#define FIXED_ID(name) FIXED_SEG_##name,
enum { FIXED_SEGMENTS(FIXED_ID) FIXED_SEGMENT_COUNT };
#undef FIXED_ID

#ifdef DECODER_BLOCK_PROFILE
#include <stdint.h>
#include "decoder_block.h"
enum { FIXED_ATTENTION_TICKS = FIXED_SEG_AV_WORK - FIXED_SEG_QK_WORK + 1 };
#ifdef DECODER_BLOCK_FIXED_T512
_Static_assert((int)FIXED_SEGMENT_COUNT == (int)DECODER_BLOCK_SEGMENTS,
               "fixed profile and response segment layouts differ");
#endif
uint64_t fixed_ticks_now(void);  // Provided by whoever links the profile build.
extern uint64_t fixed_ticks[FIXED_SEGMENT_COUNT], fixed_mark;
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
extern struct decoder_fixed_rms_sample fixed_rms_diagnostics[2][4];
void fixed_prefill_rms_diagnostic_stage(unsigned stage);
struct decoder_fixed_rms_sample *fixed_prefill_rms_diagnostic_slot(void);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
extern struct decoder_fixed_swiglu_sample fixed_swiglu_diagnostics[4];
#endif
#ifdef DECODER_BLOCK_FIXED_T512_MEMORY_TRACE
extern struct decoder_fixed_memory_trace fixed_memory_trace;
extern unsigned fixed_memory_tile;
#define FIXED_MEMORY_BEGIN(tile_, stage_) \
    do { fixed_memory_tile = (unsigned)(tile_); \
         fixed_memory_trace.tile[fixed_memory_tile].start[DECODER_FIXED_MEMORY_##stage_] = fixed_ticks_now(); \
    } while (0)
#define FIXED_MEMORY_END(stage_) \
    do { fixed_memory_trace.tile[fixed_memory_tile].end[DECODER_FIXED_MEMORY_##stage_] = fixed_ticks_now(); } while (0)
#define FIXED_MEMORY_ADD(field_, index_, bytes_) \
    do { fixed_memory_trace.tile[fixed_memory_tile].field_[index_] += (uint64_t)(bytes_); } while (0)
#else
#define FIXED_MEMORY_BEGIN(tile_, stage_) do { } while (0)
#define FIXED_MEMORY_END(stage_) do { } while (0)
#define FIXED_MEMORY_ADD(field_, index_, bytes_) do { } while (0)
#endif
#define FIXED_START() \
    do { \
        for (int i_ = 0; i_ < FIXED_SEGMENT_COUNT; ++i_) fixed_ticks[i_] = 0; \
        fixed_mark = fixed_ticks_now(); \
    } while (0)
#define FIXED_LAP(segment) \
    do { \
        const uint64_t now_ = fixed_ticks_now(); \
        fixed_ticks[FIXED_SEG_##segment] += now_ - fixed_mark; \
        fixed_mark = now_; \
    } while (0)
#define FIXED_MEASURE_START(name) uint64_t name = fixed_ticks_now()
#define FIXED_MEASURE_END(segment, name) \
    do { \
        fixed_ticks[FIXED_SEG_##segment] += fixed_ticks_now() - name; \
    } while (0)
#else
#define FIXED_START() do { } while (0)
#define FIXED_LAP(segment) do { } while (0)
#define FIXED_MEASURE_START(name) do { } while (0)
#define FIXED_MEASURE_END(segment, name) do { } while (0)
#define FIXED_MEMORY_BEGIN(tile_, stage_) do { } while (0)
#define FIXED_MEMORY_END(stage_) do { } while (0)
#define FIXED_MEMORY_ADD(field_, index_, bytes_) do { } while (0)
#endif
#endif
