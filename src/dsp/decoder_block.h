#ifndef QCS_DECODER_BLOCK_BLOCK_H
#define QCS_DECODER_BLOCK_BLOCK_H
#include <stddef.h>
#include <stdint.h>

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
enum { DECODER_BLOCK_PF_MAX = 32, DECODER_BLOCK_PF_TILE = 64 };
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
// DECODER_BLOCK_FF_AUDIT counters of one call: rows recomputed on one thread and how they compared.
enum { DECODER_BLOCK_FF_CHECKED, DECODER_BLOCK_FF_MISMATCH, DECODER_BLOCK_FF_ZERO_SCALE, DECODER_BLOCK_FF_SUBNORMAL_SCALE, DECODER_BLOCK_FF_COUNTERS };

enum {
    DECODER_BLOCK_HIDDEN = 896, DECODER_BLOCK_KV = 128, DECODER_BLOCK_FFN = 4864, DECODER_BLOCK_HEAD = 64,
    DECODER_BLOCK_CAPACITY = 4096, DECODER_BLOCK_BATCH = 512, DECODER_BLOCK_ROPE_ROWS = 4608,
    DECODER_BLOCK_MAGIC = 0x57374231, DECODER_BLOCK_VERSION = 1, DECODER_BLOCK_HVX = 1,
    DECODER_BLOCK_WORKERS = DECODER_BLOCK_GATE_UP_WORKERS > DECODER_BLOCK_DOWN_WORKERS ? DECODER_BLOCK_GATE_UP_WORKERS : DECODER_BLOCK_DOWN_WORKERS,
    DECODER_BLOCK_OK = 0, DECODER_BLOCK_ARGUMENT = 1, DECODER_BLOCK_NONFINITE = 2, DECODER_BLOCK_RESOURCE = 3,
    DECODER_BLOCK_BLOCK_NUMERIC = 4, DECODER_BLOCK_LINEAR_NUMERIC = 5, DECODER_BLOCK_FORMAT = 6,
};

// The weight image concatenates q/k/v/o/gate/up/down .w8pc tensors.
// The constants image concatenates norm1/norm2/q_bias/k_bias/v_bias/rope as FP32.
#define DECODER_BLOCK_WEIGHT_BYTES ((size_t)(2 * DECODER_BLOCK_HIDDEN + 2 * DECODER_BLOCK_KV + 2 * DECODER_BLOCK_FFN) * (DECODER_BLOCK_HIDDEN + 4) \
                          + (size_t)DECODER_BLOCK_HIDDEN * (DECODER_BLOCK_FFN + 4))
#define DECODER_BLOCK_CONSTANT_BYTES ((size_t)(3 * DECODER_BLOCK_HIDDEN + 2 * DECODER_BLOCK_KV + DECODER_BLOCK_ROPE_ROWS * DECODER_BLOCK_HEAD) * 4)

// DECODER_BLOCK_PROFILE builds return exclusive per-segment qtimer ticks (19.2 MHz) of one call.
enum {
    DECODER_BLOCK_SEG_QKV_PREP, DECODER_BLOCK_SEG_QKV_LINEAR, DECODER_BLOCK_SEG_BIAS_ROPE, DECODER_BLOCK_SEG_QK, DECODER_BLOCK_SEG_SOFTMAX, DECODER_BLOCK_SEG_AV,
    DECODER_BLOCK_SEG_O, DECODER_BLOCK_SEG_FFN_PREP, DECODER_BLOCK_SEG_GATE_UP, DECODER_BLOCK_SEG_SWIGLU, DECODER_BLOCK_SEG_DOWN_QUANT, DECODER_BLOCK_SEG_DOWN, DECODER_BLOCK_SEG_COMMIT,
    DECODER_BLOCK_SEGMENTS,
};

// Attention modes. DECODER_BLOCK_ATTN_AB builds take the mode in bits 16 and up of `expected`.
enum { DECODER_BLOCK_ATTN_SCALAR, DECODER_BLOCK_ATTN_VECTOR, DECODER_BLOCK_ATTN_VECTOR_PREFETCH, DECODER_BLOCK_ATTN_MODES };
// DECODER_BLOCK_ATTN_AUDIT: maxima over all heads and rows of one call, candidate against scalar on equal inputs.
enum { DECODER_BLOCK_AUDIT_QK_ABS, DECODER_BLOCK_AUDIT_QK_REL, DECODER_BLOCK_AUDIT_PROB_ABS, DECODER_BLOCK_AUDIT_AV_REL, DECODER_BLOCK_AUDIT_ATT_REL, DECODER_BLOCK_AUDITS };

struct decoder_block_response {
    uint32_t magic, version, status, backend, workers, length;
#ifdef DECODER_BLOCK_PROFILE
    uint64_t ticks[DECODER_BLOCK_SEGMENTS];
#endif
#ifdef DECODER_BLOCK_ATTN_AUDIT
    float audit[DECODER_BLOCK_AUDITS];
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
    uint32_t ffn[DECODER_BLOCK_FF_COUNTERS];
#endif
};

struct decoder_block_block;
int decoder_block_create(const void *weight, const void *constants, struct decoder_block_block **block);
void decoder_block_destroy(struct decoder_block_block *block);
int decoder_block_run(struct decoder_block_block *block, unsigned expected, unsigned rows, const float *input, float *output);
int decoder_block_reset(struct decoder_block_block *block, unsigned length);
unsigned decoder_block_length(const struct decoder_block_block *block);
void decoder_block_export(const struct decoder_block_block *block, float *key, float *value);
#ifdef DECODER_BLOCK_PROFILE
const uint64_t *decoder_block_ticks(const struct decoder_block_block *block);
#endif
#ifdef DECODER_BLOCK_PF_AB
int decoder_block_set_prefill_block(struct decoder_block_block *block, int tokens);
#endif
#ifdef DECODER_BLOCK_FF_AB
int decoder_block_set_ffn_parts(struct decoder_block_block *block, int parts);
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
const uint32_t *decoder_block_ffn_audit(const struct decoder_block_block *block);
#endif
#ifdef DECODER_BLOCK_MT_AB
int decoder_block_set_workers(struct decoder_block_block *block, int gate_up, int down);
#endif
#ifdef DECODER_BLOCK_ATTN_AB
void decoder_block_set_attn(struct decoder_block_block *block, int mode);
#endif
#ifdef DECODER_BLOCK_ATTN_AUDIT
const float *decoder_block_audit(const struct decoder_block_block *block);
#endif
#endif
