#ifndef QCS_DECODER_BLOCK_BLOCK_H
#define QCS_DECODER_BLOCK_BLOCK_H
#include <stddef.h>
#include <stdint.h>

// Dynamic builds use HMX for projection sums by default. The fixed route has its own implementation;
// DECODER_BLOCK_LINEAR_HVX keeps the former dynamic projection path as an explicit reference variant.
#if !defined(DECODER_BLOCK_QNN_ALIGNED_FIXED_A16) && !defined(DECODER_BLOCK_LINEAR_HVX) && \
    !defined(DECODER_BLOCK_HMX)
#define DECODER_BLOCK_HMX 1
#endif
#if defined(DECODER_BLOCK_LINEAR_HVX) && defined(DECODER_BLOCK_HMX)
#error "DECODER_BLOCK_LINEAR_HVX excludes DECODER_BLOCK_HMX"
#endif

// Linear worker counts. gate/up and down default to four workers each; q/k/v/o stay on the calling
// thread. Setting both macros to 1 gives the single-worker block. DECODER_BLOCK_MT_AB builds take the
// counts per call as (gate_up << 4 | down) in bits 16 and up of `expected`.
#ifndef DECODER_BLOCK_GATE_UP_WORKERS
#define DECODER_BLOCK_GATE_UP_WORKERS 4
#endif
#ifndef DECODER_BLOCK_DOWN_WORKERS
#define DECODER_BLOCK_DOWN_WORKERS 4
#endif
#if defined(DECODER_BLOCK_MT_AB) || DECODER_BLOCK_GATE_UP_WORKERS > 1 || DECODER_BLOCK_DOWN_WORKERS > 1
#define DECODER_BLOCK_MT 1
#endif

// Prefill block size. Calls with more than one row run projections over blocks of this many tokens
// (default 8); 1 keeps the row-by-row path. Single-row calls always run row by row. DECODER_BLOCK_PF_AB builds take the size per call in bits 16 and up of `expected`.
#ifndef DECODER_BLOCK_PREFILL_BLOCK
#define DECODER_BLOCK_PREFILL_BLOCK 8
#endif
#if defined(DECODER_BLOCK_PF_AB) || DECODER_BLOCK_PREFILL_BLOCK > 1
#define DECODER_BLOCK_PFB 1
#if defined(DECODER_BLOCK_PF_AB) && (defined(DECODER_BLOCK_MT_AB) || defined(DECODER_BLOCK_ATTN_AB))
#error "only one AB switch per build"
#endif
#if defined(DECODER_BLOCK_T512_PROJ_AB) || defined(DECODER_BLOCK_T512_PREFILL_64)
enum { DECODER_BLOCK_PF_MAX = 64, DECODER_BLOCK_PF_TILE = 64 };
#else
enum { DECODER_BLOCK_PF_MAX = 32, DECODER_BLOCK_PF_TILE = 64 };
#endif
#endif

#if defined(DECODER_BLOCK_T512_PROJ_AB) || defined(DECODER_BLOCK_T512_PREFILL_64)
#if !defined(DECODER_BLOCK_HMX) || !defined(DECODER_BLOCK_PFB)
#error "64-row T512 prefill requires HMX and prefill blocks"
#endif
#endif
#if defined(DECODER_BLOCK_T512_PROJ_AB) || defined(DECODER_BLOCK_T512_PROJ_OPT)
#define DECODER_BLOCK_T512_PROJECTION 1
#if !defined(DECODER_BLOCK_HMX) || !defined(DECODER_BLOCK_PFB) || !defined(DECODER_BLOCK_TAIL_EXACT)
#error "T512 projection optimization requires HMX, prefill blocks and exact scaling"
#endif
#endif
#ifdef DECODER_BLOCK_T512_PROJ_AB
#if !defined(DECODER_BLOCK_PROFILE) || DECODER_BLOCK_PREFILL_BLOCK != 32 || \
    defined(DECODER_BLOCK_T512_PREFILL_64) || defined(DECODER_BLOCK_T512_PROJ_OPT) || defined(DECODER_BLOCK_T512_PREP) || \
    defined(DECODER_BLOCK_PF_AB) || defined(DECODER_BLOCK_MT_AB) || defined(DECODER_BLOCK_FF_AB) || \
    defined(DECODER_BLOCK_T512_ATTN_AB) || defined(DECODER_BLOCK_ATTN_AB)
#error "T512 projection A/B needs its own 32-row profile build"
#endif
enum { DECODER_BLOCK_T512_PROJ_32, DECODER_BLOCK_T512_PROJ_64, DECODER_BLOCK_T512_PROJ_REUSE,
       DECODER_BLOCK_T512_PROJ_NARROW, DECODER_BLOCK_T512_PROJ_PREP, DECODER_BLOCK_T512_PROJ_INPUT,
       DECODER_BLOCK_T512_PROJ_MODES };
#endif
#if defined(DECODER_BLOCK_T512_ATTN_AB) || defined(DECODER_BLOCK_T512_PROJ_AB) || \
    defined(DECODER_BLOCK_T512_SWIGLU_AB) || defined(DECODER_BLOCK_T512_NORM_AB) || defined(DECODER_BLOCK_T512_QK16_AB)
#define DECODER_BLOCK_T512_PROFILE_AB 1
#endif
#if defined(DECODER_BLOCK_T512_PROJ_AB) || defined(DECODER_BLOCK_T512_PREP)
#define DECODER_BLOCK_T512_PREP_WORKERS 1
#if DECODER_BLOCK_GATE_UP_WORKERS != 4 || !defined(DECODER_BLOCK_PFB) || defined(DECODER_BLOCK_MT_AB)
#error "T512 preparation requires prefill blocks and the four-worker pool"
#endif
#endif
#if defined(DECODER_BLOCK_T512_ROPE_PAR) && !defined(DECODER_BLOCK_T512_PREP_WORKERS)
#error "parallel T512 bias and RoPE require the T512 preparation workers"
#endif

// Parts for SwiGLU and the down input quantization in block prefill; 1 keeps them on the calling
// thread. Single-row calls stay on the calling thread unless DECODER_BLOCK_FFN_DECODE is also defined.
// DECODER_BLOCK_FF_AB builds take the count per call in bits 16 and up of `expected`.
#ifndef DECODER_BLOCK_FFN_WORKERS
// Default: four parts wherever block prefill runs on the four-thread pool.
#if DECODER_BLOCK_GATE_UP_WORKERS == 4 && (defined(DECODER_BLOCK_PF_AB) || DECODER_BLOCK_PREFILL_BLOCK > 1)
#define DECODER_BLOCK_FFN_WORKERS 4
#else
#define DECODER_BLOCK_FFN_WORKERS 1
#endif
#endif
#if defined(DECODER_BLOCK_FF_AB) || DECODER_BLOCK_FFN_WORKERS > 1
#define DECODER_BLOCK_FF 1
#if !defined(DECODER_BLOCK_MT) || DECODER_BLOCK_FFN_WORKERS > DECODER_BLOCK_GATE_UP_WORKERS
#error "the FFN split runs on the gate/up worker pool"
#endif
#if defined(DECODER_BLOCK_FF_AB) && (defined(DECODER_BLOCK_MT_AB) || defined(DECODER_BLOCK_ATTN_AB) || defined(DECODER_BLOCK_PF_AB))
#error "only one AB switch per build"
#endif
#endif
#if defined(DECODER_BLOCK_FF_AUDIT) && !defined(DECODER_BLOCK_FF)
#error "DECODER_BLOCK_FF_AUDIT requires the FFN split"
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
#if !defined(DECODER_BLOCK_PROFILE) || !defined(DECODER_BLOCK_FF) || !defined(DECODER_BLOCK_PFB) || \
    defined(DECODER_BLOCK_T512_ATTN_AB) || defined(DECODER_BLOCK_T512_PROJ_AB) || \
    defined(DECODER_BLOCK_PF_AB) || defined(DECODER_BLOCK_FF_AB) || defined(DECODER_BLOCK_MT_AB) || \
    defined(DECODER_BLOCK_T512_SWIGLU_HVX) || defined(DECODER_BLOCK_T512_SWIGLU_RECIP)
#error "T512 SwiGLU A/B needs its own profile build with the FFN split"
#endif
#endif
#if defined(DECODER_BLOCK_T512_SWIGLU_RECIP) && !defined(DECODER_BLOCK_T512_SWIGLU_HVX)
#error "T512 SwiGLU reciprocal requires the HVX SwiGLU build"
#endif
enum { DECODER_BLOCK_SWIGLU_SCALAR, DECODER_BLOCK_SWIGLU_EXP, DECODER_BLOCK_SWIGLU_RECIP,
       DECODER_BLOCK_T512_SWIGLU_MODES };
#if defined(DECODER_BLOCK_T512_SWIGLU_AB) || defined(DECODER_BLOCK_T512_SWIGLU_HVX)
#define DECODER_BLOCK_SWIGLU_HVX_ENABLED 1
#if !defined(DECODER_BLOCK_FF) || !defined(DECODER_BLOCK_PFB)
#error "T512 HVX SwiGLU requires block prefill and the FFN split"
#endif
#endif
// Threads that share the attention heads; 1 keeps attention on the calling thread. Rows attending to
// fewer than DECODER_BLOCK_ATTN_PARALLEL_ROWS positions stay on the calling thread. Profile builds
// charge a split attention entirely to the QK segment.
#ifndef DECODER_BLOCK_ATTN_WORKERS
// Default: four parts with the fixed HVX attention on the four-thread pool; reference and audit builds
// keep one.
#if DECODER_BLOCK_GATE_UP_WORKERS == 4 && !defined(DECODER_BLOCK_ATTN_FORCE_SCALAR) && \
    !defined(DECODER_BLOCK_ATTN_AB) && !defined(DECODER_BLOCK_ATTN_AUDIT) && !defined(DECODER_BLOCK_MT_AB)
#define DECODER_BLOCK_ATTN_WORKERS 4
#else
#define DECODER_BLOCK_ATTN_WORKERS 1
#endif
#endif
#ifndef DECODER_BLOCK_ATTN_PARALLEL_ROWS
#define DECODER_BLOCK_ATTN_PARALLEL_ROWS 64
#endif
#if DECODER_BLOCK_ATTN_WORKERS > 1
#if !defined(DECODER_BLOCK_MT) || DECODER_BLOCK_ATTN_WORKERS > DECODER_BLOCK_GATE_UP_WORKERS
#error "the attention split runs on the gate/up worker pool"
#endif
#if defined(DECODER_BLOCK_ATTN_FORCE_SCALAR) || defined(DECODER_BLOCK_ATTN_AB) || defined(DECODER_BLOCK_ATTN_AUDIT) || defined(DECODER_BLOCK_MT_AB)
#error "the attention split supports only the fixed HVX attention"
#endif
#endif
#if defined(DECODER_BLOCK_T512_ATTN_AB) || defined(DECODER_BLOCK_T512_ATTN_BATCH)
#define DECODER_BLOCK_T512_ATTN 1
#if DECODER_BLOCK_ATTN_WORKERS < 2 || !defined(DECODER_BLOCK_PFB)
#error "T512 attention batching requires prefill blocks and attention workers"
#endif
#if defined(DECODER_BLOCK_T512_ATTN_AB) && (!defined(DECODER_BLOCK_PROFILE) || defined(DECODER_BLOCK_T512_ATTN_BATCH) || defined(DECODER_BLOCK_PF_AB) || defined(DECODER_BLOCK_FF_AB))
#error "T512 attention A/B needs its own profile build"
#endif
enum { DECODER_BLOCK_T512_ATTN_ROW, DECODER_BLOCK_T512_ATTN_DISPATCH, DECODER_BLOCK_T512_ATTN_PAIR,
       DECODER_BLOCK_T512_ATTN_QUAD, DECODER_BLOCK_T512_ATTN_OCT, DECODER_BLOCK_T512_ATTN_MODES };
#if defined(DECODER_BLOCK_T512_ATTN_AB) || DECODER_BLOCK_T512_ATTN_BATCH >= 4
#define DECODER_BLOCK_T512_ATTN_OCT_ENABLED 1
#endif
#endif
#if defined(DECODER_BLOCK_T512_SOFTMAX_HVX) && !defined(DECODER_BLOCK_T512_ATTN_BATCH)
#error "T512 HVX softmax requires an explicit batched attention mode"
#endif
#if defined(DECODER_BLOCK_T512_NORM_AB) || defined(DECODER_BLOCK_T512_ATTN_RECIP) || \
    defined(DECODER_BLOCK_T512_AV16_HMX)
#define DECODER_BLOCK_T512_NORM_RECIP_ENABLED 1
#if !defined(DECODER_BLOCK_T512_ATTN_BATCH)
#error "T512 attention normalization requires batched attention"
#endif
#endif
#if defined(DECODER_BLOCK_T512_NORM_AB) && (!defined(DECODER_BLOCK_PROFILE) || \
    defined(DECODER_BLOCK_T512_ATTN_RECIP) || defined(DECODER_BLOCK_T512_ATTN_AB) || \
    defined(DECODER_BLOCK_T512_SWIGLU_AB) || defined(DECODER_BLOCK_T512_PROJ_AB) || \
    defined(DECODER_BLOCK_PF_AB) || defined(DECODER_BLOCK_FF_AB) || defined(DECODER_BLOCK_MT_AB))
#error "T512 attention normalization A/B requires a dedicated profile build"
#endif
#if defined(DECODER_BLOCK_T512_QK16_AB) || defined(DECODER_BLOCK_T512_QK16_HMX) || \
    defined(DECODER_BLOCK_T512_AV16_SCALAR) || defined(DECODER_BLOCK_T512_AV16_HMX)
#define DECODER_BLOCK_T512_QK16_ENABLED 1
#if !defined(DECODER_BLOCK_HMX) || !defined(DECODER_BLOCK_T512_PREFILL_64) || !defined(DECODER_BLOCK_T512_ATTN_BATCH)
#error "T512 HMX QK16 requires HMX, 64-row T512 prefill and batched attention"
#endif
#if defined(DECODER_BLOCK_T512_AV16_SCALAR) && \
    (defined(DECODER_BLOCK_T512_QK16_AB) || defined(DECODER_BLOCK_T512_QK16_HMX) || \
     defined(DECODER_BLOCK_T512_AV16_HMX))
#error "T512 scalar AV16 selects QK16 and cannot be combined with another QK16 mode"
#endif
#if defined(DECODER_BLOCK_T512_AV16_HMX) && \
    (defined(DECODER_BLOCK_T512_QK16_AB) || defined(DECODER_BLOCK_T512_QK16_HMX))
#error "T512 HMX AV16 selects QK16 and cannot be combined with another QK16 mode"
#endif
#if defined(DECODER_BLOCK_T512_AV16_SCALAR) || defined(DECODER_BLOCK_T512_AV16_HMX)
#define DECODER_BLOCK_T512_AV16_ENABLED 1
#endif
#endif
#if defined(DECODER_BLOCK_T512_AV16_TIMING) && \
    (!defined(DECODER_BLOCK_PROFILE) || !defined(DECODER_BLOCK_T512_AV16_HMX))
#error "AV16 timing requires a profile HMX AV16 build"
#endif
#if defined(DECODER_BLOCK_T512_AV16_P16_HVX) && !defined(DECODER_BLOCK_T512_AV16_HMX)
#error "HVX P16 requires the experimental HMX AV16 path"
#endif
#if defined(DECODER_BLOCK_T512_AV16_FUSED_P16) && \
    (!defined(DECODER_BLOCK_T512_AV16_P16_HVX) || !defined(DECODER_BLOCK_T512_SOFTMAX_HVX))
#error "fused P16 requires HVX P16 and HVX softmax"
#endif
#if defined(DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL) && \
    (!defined(DECODER_BLOCK_T512_AV16_TIMING) || !defined(DECODER_BLOCK_T512_AV16_FUSED_P16) || \
     DECODER_BLOCK_ATTN_WORKERS != 4)
#error "AV16 softmax detail requires four-worker fused P16 timing"
#endif
#if defined(DECODER_BLOCK_T512_QK16_AB) && (!defined(DECODER_BLOCK_PROFILE) || \
    defined(DECODER_BLOCK_T512_QK16_HMX) || defined(DECODER_BLOCK_T512_ATTN_AB) || \
    defined(DECODER_BLOCK_T512_NORM_AB) || defined(DECODER_BLOCK_T512_SWIGLU_AB) || \
    defined(DECODER_BLOCK_T512_PROJ_AB) || defined(DECODER_BLOCK_PF_AB) || \
    defined(DECODER_BLOCK_FF_AB) || defined(DECODER_BLOCK_MT_AB))
#error "T512 HMX QK16 A/B requires a dedicated profile build"
#endif
// DECODER_BLOCK_FF_AUDIT counters of one call: rows recomputed on one thread and how they compared.
enum { DECODER_BLOCK_FF_CHECKED, DECODER_BLOCK_FF_MISMATCH, DECODER_BLOCK_FF_ZERO_SCALE, DECODER_BLOCK_FF_SUBNORMAL_SCALE, DECODER_BLOCK_FF_COUNTERS };

enum {
    DECODER_BLOCK_HIDDEN = 896, DECODER_BLOCK_KV = 128, DECODER_BLOCK_FFN = 4864, DECODER_BLOCK_HEAD = 64,
    DECODER_BLOCK_CAPACITY = 4096, DECODER_BLOCK_BATCH = 512, DECODER_BLOCK_ROPE_ROWS = 4608,
    DECODER_BLOCK_MAGIC = 0x57374231, DECODER_BLOCK_VERSION = 1, DECODER_BLOCK_HVX = 1,
    // Backend 2 means HMX projections in a dynamic-route reply and the fixed block in a fixed-route reply;
    // the route recorded in the build identity tells them apart.
    DECODER_BLOCK_BACKEND_HMX = 2, DECODER_BLOCK_FIXED = 2, DECODER_BLOCK_FIXED_WORKERS = 4,
    DECODER_BLOCK_WORKERS = DECODER_BLOCK_GATE_UP_WORKERS > DECODER_BLOCK_DOWN_WORKERS ? DECODER_BLOCK_GATE_UP_WORKERS : DECODER_BLOCK_DOWN_WORKERS,
    DECODER_BLOCK_OK = 0, DECODER_BLOCK_ARGUMENT = 1, DECODER_BLOCK_NONFINITE = 2, DECODER_BLOCK_RESOURCE = 3,
    DECODER_BLOCK_BLOCK_NUMERIC = 4, DECODER_BLOCK_LINEAR_NUMERIC = 5, DECODER_BLOCK_FORMAT = 6,
    DECODER_BLOCK_DIAGNOSTIC_STOP = 7, DECODER_BLOCK_ENGINE_FAULT = 8,
};

// Dynamic default builds run projection sums on HMX; the reply reports which backend ran.
#ifdef DECODER_BLOCK_HMX
#define DECODER_BLOCK_BACKEND DECODER_BLOCK_BACKEND_HMX
#else
#define DECODER_BLOCK_BACKEND DECODER_BLOCK_HVX
#endif

// The weight image concatenates q/k/v/o/gate/up/down .w8pc tensors.
// The constants image concatenates norm1/norm2/q_bias/k_bias/v_bias/rope as FP32.
#define DECODER_BLOCK_WEIGHT_BYTES ((size_t)(2 * DECODER_BLOCK_HIDDEN + 2 * DECODER_BLOCK_KV + 2 * DECODER_BLOCK_FFN) * (DECODER_BLOCK_HIDDEN + 4) \
                          + (size_t)DECODER_BLOCK_HIDDEN * (DECODER_BLOCK_FFN + 4))
#define DECODER_BLOCK_CONSTANT_BYTES ((size_t)(3 * DECODER_BLOCK_HIDDEN + 2 * DECODER_BLOCK_KV + DECODER_BLOCK_ROPE_ROWS * DECODER_BLOCK_HEAD) * 4)

// DECODER_BLOCK_PROFILE builds return exclusive per-segment qtimer ticks (19.2 MHz) of one call.
enum {
    DECODER_BLOCK_SEG_QKV_PREP, DECODER_BLOCK_SEG_QKV_LINEAR, DECODER_BLOCK_SEG_BIAS_ROPE, DECODER_BLOCK_SEG_QK, DECODER_BLOCK_SEG_SOFTMAX, DECODER_BLOCK_SEG_AV,
    DECODER_BLOCK_SEG_O, DECODER_BLOCK_SEG_FFN_PREP, DECODER_BLOCK_SEG_GATE_UP, DECODER_BLOCK_SEG_SWIGLU, DECODER_BLOCK_SEG_DOWN_QUANT, DECODER_BLOCK_SEG_DOWN, DECODER_BLOCK_SEG_COMMIT,
    // Breakdown of the projection segments above (QKV_LINEAR, O, GATE_UP, DOWN): these overlap them and
    // add no time of their own. They are zero without DECODER_BLOCK_HMX.
    DECODER_BLOCK_SEG_PROJ_PACK, DECODER_BLOCK_SEG_PROJ_MOVE, DECODER_BLOCK_SEG_PROJ_HMX,
    DECODER_BLOCK_SEG_PROJ_READBACK, DECODER_BLOCK_SEG_PROJ_TAIL,
    DECODER_BLOCK_SEG_PROJ_CLEAR,     // accumulator clears, split out of PROJ_HMX
#ifndef DECODER_BLOCK_FIXED_T512
    DECODER_BLOCK_SEG_O_QUANT,        // attention output copy and quantization before O
    DECODER_BLOCK_SEG_DOWN_RESIDUAL,  // residual add and finiteness check after down
#endif
#ifdef DECODER_BLOCK_T512_PROJ_AB
    DECODER_BLOCK_SEG_INPUT_CHECK,
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
    // Worker-time sums, nested within SWIGLU. Do not add them to wall time.
    DECODER_BLOCK_SEG_SWIGLU_EXP_WORKERS, DECODER_BLOCK_SEG_SWIGLU_FINISH_WORKERS,
    DECODER_BLOCK_SEG_SWIGLU_QUANT_WORKERS,
#endif
#ifdef DECODER_BLOCK_T512_NORM_AB
    DECODER_BLOCK_SEG_ATTN_NORM_WORKERS,  // worker-time sum nested within QK
#endif
#ifdef DECODER_BLOCK_T512_QK16_AB
    // These also add up to the QK16 portion of the attention interval.
    DECODER_BLOCK_SEG_QK16_KEY, DECODER_BLOCK_SEG_QK16_QUERY,
    DECODER_BLOCK_SEG_QK16_HMX, DECODER_BLOCK_SEG_QK16_RESTORE,
#endif
#ifdef DECODER_BLOCK_T512_AV16_TIMING
    // Nested diagnostic ticks, not additional exclusive segments. Worker sums overlap.
    DECODER_BLOCK_SEG_AV16_V_QUANT, DECODER_BLOCK_SEG_AV16_V_PACK, DECODER_BLOCK_SEG_AV16_QK,
    DECODER_BLOCK_SEG_AV16_WORKER_WALL, DECODER_BLOCK_SEG_AV16_SOFTMAX_WORKERS,
    DECODER_BLOCK_SEG_AV16_P16_WORKERS, DECODER_BLOCK_SEG_AV16_P_PACK,
    DECODER_BLOCK_SEG_AV16_HMX, DECODER_BLOCK_SEG_AV16_RESTORE,
    DECODER_BLOCK_SEG_AV16_TAIL, DECODER_BLOCK_SEG_AV16_DIVIDE, DECODER_BLOCK_SEG_AV16_FINAL_WALL,
#endif
#ifdef DECODER_BLOCK_FIXED_T512
    // Nested profile-only timings within the T512 input, residual, and AV segments.
    DECODER_BLOCK_SEG_FIXED_T512_INPUT_CHECK, DECODER_BLOCK_SEG_FIXED_T512_INPUT_ENCODE,
    DECODER_BLOCK_SEG_FIXED_T512_RESIDUAL1_WORK, DECODER_BLOCK_SEG_FIXED_T512_RESIDUAL2_WORK,
    DECODER_BLOCK_SEG_FIXED_T512_AV_PACK_WORK, DECODER_BLOCK_SEG_FIXED_T512_AV_HMX_WORK,
    DECODER_BLOCK_SEG_FIXED_T512_AV_READBACK_WORK, DECODER_BLOCK_SEG_FIXED_T512_AV_REQUANT_WORK,
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PRODUCER_PROFILE
    DECODER_BLOCK_SEG_FIXED_PROJ_ACT_PACK, DECODER_BLOCK_SEG_FIXED_PROJ_WEIGHT_COPY,
    DECODER_BLOCK_SEG_FIXED_PROJ_HMX_MM, DECODER_BLOCK_SEG_FIXED_PROJ_READBACK,
    DECODER_BLOCK_SEG_FIXED_PROJ_MERGE,
#endif
    DECODER_BLOCK_SEGMENTS,
};

// Attention modes. DECODER_BLOCK_ATTN_AB builds take the mode in bits 16 and up of `expected`.
enum { DECODER_BLOCK_ATTN_SCALAR, DECODER_BLOCK_ATTN_VECTOR, DECODER_BLOCK_ATTN_VECTOR_PREFETCH, DECODER_BLOCK_ATTN_MODES };
// DECODER_BLOCK_ATTN_AUDIT: maxima over all heads and rows of one call, candidate against scalar on equal inputs.
enum { DECODER_BLOCK_AUDIT_QK_ABS, DECODER_BLOCK_AUDIT_QK_REL, DECODER_BLOCK_AUDIT_PROB_ABS, DECODER_BLOCK_AUDIT_AV_REL, DECODER_BLOCK_AUDIT_ATT_REL, DECODER_BLOCK_AUDITS };

#ifdef DECODER_BLOCK_PROFILE
// expf coverage counters of one call. The thresholds come from an exhaustive sweep of the v73 libm on the
// simulator: below EXP_SKIP_LOW expf returns +0 and above EXP_SKIP_HIGH it returns 0x3fd9c7dc, so those
// arguments could be replaced without calling expf. Counting only; the call itself is unchanged.
enum { DECODER_BLOCK_EXP_SOFTMAX, DECODER_BLOCK_EXP_SWIGLU, DECODER_BLOCK_EXP_KINDS };
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
enum {
    DECODER_AV16_DETAIL_MAX, DECODER_AV16_DETAIL_SHORT, DECODER_AV16_DETAIL_PREP,
    DECODER_AV16_DETAIL_QH, DECODER_AV16_DETAIL_FALLBACK, DECODER_AV16_DETAIL_PACK,
    DECODER_AV16_DETAIL_TAIL, DECODER_AV16_DETAIL_TOTAL, DECODER_AV16_DETAIL_ROWS,
    DECODER_AV16_DETAIL_SHORT_ROWS, DECODER_AV16_DETAIL_LONG_ROWS, DECODER_AV16_DETAIL_ELEMENTS,
    DECODER_AV16_DETAIL_TAIL_ELEMENTS, DECODER_AV16_DETAIL_FALLBACK_ROWS,
    DECODER_AV16_DETAIL_RESERVED0, DECODER_AV16_DETAIL_RESERVED1, DECODER_AV16_DETAIL_FIELDS
};
enum { DECODER_AV16_DETAIL_WORKERS = 4 };
#endif
#define DECODER_BLOCK_EXP_SKIP_LOW (-88.029686f)
#define DECODER_BLOCK_EXP_SKIP_HIGH (88.0297012f)
#define DECODER_BLOCK_EXP_COUNT(calls, skippable, kind, argument) do { \
    (calls)[kind]++; \
    if ((argument) < DECODER_BLOCK_EXP_SKIP_LOW || (argument) > DECODER_BLOCK_EXP_SKIP_HIGH) \
        (skippable)[kind]++; \
} while (0)
#endif

#ifdef DECODER_BLOCK_FIXED_T512_MEMORY_TRACE
#if !defined(DECODER_BLOCK_QNN_ALIGNED_FIXED_A16) || !defined(DECODER_BLOCK_FIXED_T512) || \
    !defined(DECODER_BLOCK_PROFILE)
#error "fixed T512 memory tracing requires the fixed T512 profile build"
#endif
enum { DECODER_FIXED_MEMORY_TILES = 8, DECODER_FIXED_MEMORY_STAGES = 4,
       DECODER_FIXED_MEMORY_QK = 0, DECODER_FIXED_MEMORY_SCORE, DECODER_FIXED_MEMORY_SOFTMAX,
       DECODER_FIXED_MEMORY_AV };
struct decoder_fixed_memory_tile {
    uint64_t start[DECODER_FIXED_MEMORY_STAGES], end[DECODER_FIXED_MEMORY_STAGES];
    uint64_t activation[2], weights[2], readback[2];
};
struct decoder_fixed_memory_trace {
    struct decoder_fixed_memory_tile tile[DECODER_FIXED_MEMORY_TILES];
};
#endif

#ifdef DECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS
struct decoder_fixed_runtime_sample {
    uint64_t qtimer, pcycles;
    uint32_t q6_hz, hmx_hz, dcvs_enabled;
    int32_t q6_rc, hmx_rc, dcvs_rc;
    uint32_t stack_base, stack_size;
    int32_t stack_base_rc, stack_size_rc;
    uint32_t attr_stack_addr, attr_stack_size;
    int32_t attr_rc;
    uint32_t vtcm_plan_bytes, vtcm_total_bytes, vtcm_avail_bytes;
    int32_t vtcm_query_rc;
};
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
struct decoder_fixed_swiglu_sample {
    uint64_t lookup_ticks, math_ticks, fallback_ticks, samples, rejected_blocks;
};
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
struct decoder_fixed_rms_sample {
    uint64_t rows, whole_rows, fallback_lanes, exact_roots, root_ticks, fallback_ticks, worker_ticks;
    uint64_t helper_calls, empty_helpers, skipped_helpers, inspected_lanes;
};
#endif

struct decoder_block_response {
    uint32_t magic, version, status, backend, workers, length;
#ifdef DECODER_BLOCK_PROFILE
    uint64_t ticks[DECODER_BLOCK_SEGMENTS];
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
    struct decoder_fixed_rms_sample rms[2][4];
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
    struct decoder_fixed_swiglu_sample swiglu[4];
#endif
#ifdef DECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS
    struct decoder_fixed_runtime_sample runtime[2];
#endif
    uint64_t exp_calls[DECODER_BLOCK_EXP_KINDS], exp_skippable[DECODER_BLOCK_EXP_KINDS];
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
    uint64_t av16_detail[DECODER_AV16_DETAIL_WORKERS][DECODER_AV16_DETAIL_FIELDS];
#endif
#ifdef DECODER_BLOCK_T512_PROFILE_AB
    uint64_t attn_jobs, attn_wait_ticks;
#endif
#ifdef DECODER_BLOCK_T512_PROJ_AB
    uint64_t proj_packs, proj_narrow;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_MEMORY_TRACE
    struct decoder_fixed_memory_trace memory;
#endif
#endif
#ifdef DECODER_BLOCK_ATTN_AUDIT
    float audit[DECODER_BLOCK_AUDITS];
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
    uint32_t ffn[DECODER_BLOCK_FF_COUNTERS];
#endif
};

struct decoder_block;
int decoder_block_create(const void *weight, const void *constants, struct decoder_block **block);
void decoder_block_destroy(struct decoder_block *block);
int decoder_block_run(struct decoder_block *block, unsigned expected, unsigned rows, const float *input, float *output);
int decoder_block_reset(struct decoder_block *block, unsigned length);
unsigned decoder_block_length(const struct decoder_block *block);
void decoder_block_export(const struct decoder_block *block, float *key, float *value);
#ifdef DECODER_BLOCK_PROFILE
const uint64_t *decoder_block_ticks(const struct decoder_block *block);
// [0] is the softmax and [1] the SwiGLU: calls and how many the skip rules would replace.
const uint64_t *decoder_block_exp_calls(const struct decoder_block *block);
const uint64_t *decoder_block_exp_skippable(const struct decoder_block *block);
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
const uint64_t *decoder_block_av16_detail(const struct decoder_block *block);
#endif
#endif
#ifdef DECODER_BLOCK_T512_ATTN_AB
int decoder_block_set_t512_attn(struct decoder_block *block, int mode);
#endif
#ifdef DECODER_BLOCK_T512_NORM_AB
int decoder_block_set_t512_norm(struct decoder_block *block, int mode);
#endif
#ifdef DECODER_BLOCK_T512_QK16_AB
int decoder_block_set_t512_qk16(struct decoder_block *block, int mode);
#endif
#ifdef DECODER_BLOCK_T512_PROJ_AB
int decoder_block_set_t512_proj(struct decoder_block *block, int mode);
void decoder_block_t512_proj_profile(const struct decoder_block *block, struct decoder_block_response *reply);
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
int decoder_block_set_t512_swiglu(struct decoder_block *block, int mode);
#endif
#ifdef DECODER_BLOCK_T512_PROFILE_AB
void decoder_block_t512_attn_profile(const struct decoder_block *block, struct decoder_block_response *reply);
#endif
#ifdef DECODER_BLOCK_PF_AB
int decoder_block_set_prefill_block(struct decoder_block *block, int tokens);
#endif
#ifdef DECODER_BLOCK_FF_AB
int decoder_block_set_ffn_parts(struct decoder_block *block, int parts);
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
const uint32_t *decoder_block_ffn_audit(const struct decoder_block *block);
#endif
#ifdef DECODER_BLOCK_MT_AB
int decoder_block_set_workers(struct decoder_block *block, int gate_up, int down);
#endif
#ifdef DECODER_BLOCK_ATTN_AB
void decoder_block_set_attn(struct decoder_block *block, int mode);
#endif
#ifdef DECODER_BLOCK_ATTN_AUDIT
const float *decoder_block_audit(const struct decoder_block *block);
#endif
#endif
