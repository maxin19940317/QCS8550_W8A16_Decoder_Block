// Quantized decoder block implementation using HMX projection sums and HVX attention by default.
// Attention QK/AV build switches are described below.
#include "decoder_block.h"
#include "linear_hvx.h"
#include "prefill_prepare.h"
#include "kernels.h"
#include "linear_hmx.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef DECODER_BLOCK_PROFILE
#include "HAP_perf.h"
// Charges the time since the previous mark to one segment.
#define LAP(b, seg) do { const uint64_t now_ = HAP_perf_get_qtimer_count(); \
    (b)->ticks[seg] += now_ - (b)->mark; (b)->mark = now_; } while (0)
#else
#define LAP(b, seg) ((void)0)
#endif

// QK and AV default to HVX with L2 prefetch. DECODER_BLOCK_ATTN_NO_PREFETCH drops the prefetch and
// DECODER_BLOCK_ATTN_FORCE_SCALAR selects the scalar loops.
#ifndef DECODER_BLOCK_ATTN_FORCE_SCALAR
#ifndef DECODER_BLOCK_ATTN_HVX
#define DECODER_BLOCK_ATTN_HVX 1
#endif
#if !defined(DECODER_BLOCK_ATTN_NO_PREFETCH) && !defined(DECODER_BLOCK_ATTN_PREFETCH)
#define DECODER_BLOCK_ATTN_PREFETCH 1
#endif
#elif defined(DECODER_BLOCK_ATTN_HVX)
#error "DECODER_BLOCK_ATTN_FORCE_SCALAR excludes DECODER_BLOCK_ATTN_HVX"
#endif
#if defined(DECODER_BLOCK_ATTN_HVX)
#include "attention_hvx.h"
#define KV_ALIGN __attribute__((aligned(128)))
#else
#define KV_ALIGN
#if defined(DECODER_BLOCK_ATTN_PREFETCH) || defined(DECODER_BLOCK_ATTN_AB) || defined(DECODER_BLOCK_ATTN_AUDIT)
#error "attention candidate switches require DECODER_BLOCK_ATTN_HVX"
#endif
#endif
#if defined(DECODER_BLOCK_ATTN_AB)
#define ATTN_MODE(b) ((b)->attn_mode)
#elif defined(DECODER_BLOCK_ATTN_PREFETCH)
#define ATTN_MODE(b) DECODER_BLOCK_ATTN_VECTOR_PREFETCH
#else
#define ATTN_MODE(b) DECODER_BLOCK_ATTN_VECTOR
#endif

#if defined(DECODER_BLOCK_MT) || defined(DECODER_BLOCK_PFB) || defined(DECODER_BLOCK_HMX)
#include "worker_pool.h"
#endif
#if defined(DECODER_BLOCK_FF_AB)
#define FF_PARTS(b) ((b)->ff_parts)
#else
#define FF_PARTS(b) DECODER_BLOCK_FFN_WORKERS
#endif
#if defined(DECODER_BLOCK_T512_SWIGLU_AB)
#define SWIGLU_MODE(b) ((b)->t512_swiglu_mode)
#elif defined(DECODER_BLOCK_T512_SWIGLU_RECIP)
#define SWIGLU_MODE(b) DECODER_BLOCK_SWIGLU_RECIP
#elif defined(DECODER_BLOCK_T512_SWIGLU_HVX)
#define SWIGLU_MODE(b) DECODER_BLOCK_SWIGLU_EXP
#endif
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
#if !defined(DECODER_BLOCK_HMX) || !defined(DECODER_BLOCK_FF) || !defined(DECODER_BLOCK_PFB) || \
    !defined(DECODER_BLOCK_SWIGLU_HVX_ENABLED) || DECODER_BLOCK_FFN_WORKERS != 4 || \
    defined(DECODER_BLOCK_FF_AB) || defined(DECODER_BLOCK_MT_AB)
#error "HMX FFN tile fusion requires the fixed four-worker qhmath prefill path"
#endif
#if !defined(DECODER_BLOCK_T512_PROJECTION) || \
    (!defined(DECODER_BLOCK_T512_SWIGLU_HVX) && !defined(DECODER_BLOCK_T512_SWIGLU_RECIP) && \
     !defined(DECODER_BLOCK_T512_SWIGLU_AB))
#error "HMX FFN tile fusion requires T512 projection and an explicit SwiGLU mode"
#endif
#endif
#if defined(DECODER_BLOCK_PF_AB)
#define PF_BLOCK(b) ((b)->pf_block)
#else
#define PF_BLOCK(b) DECODER_BLOCK_PREFILL_BLOCK
#endif
#if defined(DECODER_BLOCK_MT_AB)
#define GATE_UP_PARTS(b) ((b)->gate_up_parts)
#define DOWN_PARTS(b) ((b)->down_parts)
#define POOL_THREADS DECODER_BLOCK_MT_MAX
#else
#define GATE_UP_PARTS(b) DECODER_BLOCK_GATE_UP_WORKERS
#define DOWN_PARTS(b) DECODER_BLOCK_DOWN_WORKERS
#define POOL_THREADS DECODER_BLOCK_WORKERS
#endif

enum { H = DECODER_BLOCK_HIDDEN, D = DECODER_BLOCK_HEAD, F = DECODER_BLOCK_FFN, V = DECODER_BLOCK_KV };
enum { Q, K, V_PROJ, O, GATE, UP, DOWN, PROJECTIONS };
static const int widths[PROJECTIONS] = {H,H,H,H,H,H,F};
static const int outputs[PROJECTIONS] = {H,V,V,H,F,F,H};

struct decoder_block {
    const int8_t *w[PROJECTIONS];
    const float *scale[PROJECTIONS];
    const float *norm1, *norm2, *bq, *bk, *bv, *rope;
    unsigned length;
    float key[DECODER_BLOCK_CAPACITY][V] KV_ALIGN, value[DECODER_BLOCK_CAPACITY][V] KV_ALIGN;
    float next_key[DECODER_BLOCK_BATCH][V] KV_ALIGN, next_value[DECODER_BLOCK_BATCH][V] KV_ALIGN, next_y[DECODER_BLOCK_BATCH][H];
    float x[H] __attribute__((aligned(128)));
    float z[F] __attribute__((aligned(128)));
    float u[F], query[H] KV_ALIGN, att[H] KV_ALIGN, residual[H], score[DECODER_BLOCK_CAPACITY];
#ifdef DECODER_BLOCK_ATTN_AB
    int attn_mode;
#endif
#ifdef DECODER_BLOCK_ATTN_AUDIT
    float audit[DECODER_BLOCK_AUDITS], ref_score[DECODER_BLOCK_CAPACITY], raw_score[DECODER_BLOCK_CAPACITY];
#endif
    int16_t aq[F] __attribute__((aligned(128)));
    uint8_t low[F] __attribute__((aligned(128)));
    int8_t high[F] __attribute__((aligned(128)));
    int64_t sum[F];
#ifdef DECODER_BLOCK_MT
    struct decoder_block_pool pool;
#endif
#if DECODER_BLOCK_ATTN_WORKERS > 1
    float split_score[DECODER_BLOCK_ATTN_WORKERS][DECODER_BLOCK_CAPACITY];
    int split_status[DECODER_BLOCK_ATTN_WORKERS];
#ifdef DECODER_BLOCK_T512_SOFTMAX_HVX
    float softmax_scratch[DECODER_BLOCK_ATTN_WORKERS][DECODER_BLOCK_BATCH] __attribute__((aligned(128)));
#endif
#endif
#ifdef DECODER_BLOCK_T512_ATTN
    float pair_score[DECODER_BLOCK_ATTN_WORKERS][DECODER_BLOCK_BATCH];
    float quad_score[DECODER_BLOCK_ATTN_WORKERS][3][DECODER_BLOCK_BATCH];
#ifdef DECODER_BLOCK_T512_ATTN_OCT_ENABLED
    float oct_score[DECODER_BLOCK_ATTN_WORKERS][7][DECODER_BLOCK_BATCH];
#endif
#endif
#ifdef DECODER_BLOCK_T512_ATTN_AB
    int t512_attn_mode;
#endif
#ifdef DECODER_BLOCK_T512_NORM_AB
    int t512_norm_mode;
#endif
#ifdef DECODER_BLOCK_T512_QK16_AB
    int t512_qk16_mode;
#endif
#ifdef DECODER_BLOCK_T512_AV16_ENABLED
    const int16_t *av16_values;
    const float *av16_scales;
#endif
#ifdef DECODER_BLOCK_T512_PROFILE_AB
    uint64_t attn_jobs, attn_wait_ticks;
#endif
#ifdef DECODER_BLOCK_T512_PROJ_AB
    int t512_proj_mode;
    uint64_t proj_packs, proj_narrow;
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
    int t512_swiglu_mode;
#endif
#ifdef DECODER_BLOCK_SWIGLU_HVX_ENABLED
    float swiglu_scratch[DECODER_BLOCK_FFN_WORKERS][F / 2] __attribute__((aligned(128)));
#endif
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
    float ffn_tile_gate[DECODER_HMX_ROWS * 32] __attribute__((aligned(128)));
    float ffn_tile_up[DECODER_HMX_ROWS * 32] __attribute__((aligned(128)));
    uint32_t ffn_tile_amax[DECODER_HMX_ROWS];
    int ffn_tile_status[DECODER_BLOCK_FFN_WORKERS];
#endif
#ifdef DECODER_BLOCK_PF_AB
    int pf_block;
#endif
#ifdef DECODER_BLOCK_FF_AB
    int ff_parts;
#endif
#ifdef DECODER_BLOCK_FF
    uint32_t ff_bits[DECODER_BLOCK_BATCH];
    float ff_scale[DECODER_BLOCK_BATCH];
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
    uint32_t ff_counters[DECODER_BLOCK_FF_COUNTERS];
    float ff_shadow_z[DECODER_BLOCK_PF_MAX][F] __attribute__((aligned(128)));
    int16_t ff_shadow_aq[F] __attribute__((aligned(128)));
#endif
#ifdef DECODER_BLOCK_PFB
    float pf_z[DECODER_BLOCK_PF_MAX][F] __attribute__((aligned(128)));
    float pf_u[DECODER_BLOCK_PF_MAX][F] __attribute__((aligned(128)));
    float pf_query[DECODER_BLOCK_PF_MAX][H] __attribute__((aligned(128)));
    float pf_residual[DECODER_BLOCK_PF_MAX][H], pf_scale[DECODER_BLOCK_PF_MAX];
    int16_t pf_aq[DECODER_BLOCK_PF_MAX * F] __attribute__((aligned(128)));
#endif
#ifdef DECODER_BLOCK_MT_AB
    int gate_up_parts, down_parts;
#endif
#ifdef DECODER_BLOCK_PROFILE
    uint64_t mark, ticks[DECODER_BLOCK_SEGMENTS];
    uint64_t exp_calls[DECODER_BLOCK_EXP_KINDS], exp_skippable[DECODER_BLOCK_EXP_KINDS];
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
    uint64_t av16_detail[DECODER_AV16_DETAIL_WORKERS][DECODER_AV16_DETAIL_FIELDS] __attribute__((aligned(128)));
#endif
#endif
#ifdef DECODER_BLOCK_HMX
    struct decoder_hmx *hmx;
#endif
};
#ifdef DECODER_BLOCK_PROFILE
const uint64_t *decoder_block_ticks(const struct decoder_block *block) { return block->ticks; }
const uint64_t *decoder_block_exp_calls(const struct decoder_block *block) { return block->exp_calls; }
const uint64_t *decoder_block_exp_skippable(const struct decoder_block *block) { return block->exp_skippable; }
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
const uint64_t *decoder_block_av16_detail(const struct decoder_block *block) { return block->av16_detail[0]; }
#endif
#endif
#ifdef DECODER_BLOCK_T512_ATTN_AB
int decoder_block_set_t512_attn(struct decoder_block *block, int mode) {
    if (mode < 0 || mode >= DECODER_BLOCK_T512_ATTN_MODES) return DECODER_BLOCK_ARGUMENT;
    block->t512_attn_mode = mode;
    return DECODER_BLOCK_OK;
}

#endif
#ifdef DECODER_BLOCK_T512_PROFILE_AB
void decoder_block_t512_attn_profile(const struct decoder_block *block, struct decoder_block_response *reply) {
    reply->attn_jobs = block->attn_jobs;
    reply->attn_wait_ticks = block->attn_wait_ticks;
}
#endif
#ifdef DECODER_BLOCK_T512_NORM_AB
int decoder_block_set_t512_norm(struct decoder_block *block, int mode) {
    if (mode != 0 && mode != 1) return DECODER_BLOCK_ARGUMENT;
    block->t512_norm_mode = mode;
    return DECODER_BLOCK_OK;
}
#endif

#ifdef DECODER_BLOCK_T512_AV16_HMX
static int attend_av16_finalize(struct decoder_block *b, float *scores, float *att, unsigned first) {
#ifdef DECODER_BLOCK_T512_AV16_TIMING
    uint64_t worker_ticks[DECODER_BLOCK_ATTN_WORKERS][2] = {{0}};
    const uint64_t start = HAP_perf_get_qtimer_count();
#endif
    const struct decoder_block_attn split = {
        .score = b->split_score[0], .fresh_value = b->next_value[0], .n = first + 1,
        .att = att, .status = b->split_status, .qk16_scores = scores,
        .av16_sums = decoder_hmx_av16_sums(b->hmx), .av16_finalize = 1,
        .normalize_hvx = 1,
#ifdef DECODER_BLOCK_T512_AV16_TIMING
        .av16_worker_ticks = worker_ticks[0],
#endif
    };
    const struct decoder_block_job job = {.parts = DECODER_BLOCK_ATTN_WORKERS, .attn = &split};
    decoder_block_pool_run(&b->pool, &job, b->low, b->high);
#ifdef DECODER_BLOCK_T512_AV16_TIMING
    b->ticks[DECODER_BLOCK_SEG_AV16_FINAL_WALL] += HAP_perf_get_qtimer_count() - start;
    for (int i = 0; i < DECODER_BLOCK_ATTN_WORKERS; ++i) {
        b->ticks[DECODER_BLOCK_SEG_AV16_TAIL] += worker_ticks[i][0];
        b->ticks[DECODER_BLOCK_SEG_AV16_DIVIDE] += worker_ticks[i][1];
    }
#endif
    for (int i = 0; i < DECODER_BLOCK_ATTN_WORKERS; ++i)
        if (b->split_status[i]) return b->split_status[i];
    return DECODER_BLOCK_OK;
}
#endif
#ifdef DECODER_BLOCK_T512_QK16_AB
int decoder_block_set_t512_qk16(struct decoder_block *block, int mode) {
    if (mode != 0 && mode != 1) return DECODER_BLOCK_ARGUMENT;
    block->t512_qk16_mode = mode;
    return DECODER_BLOCK_OK;
}
#endif
#ifdef DECODER_BLOCK_ATTN_AB
void decoder_block_set_attn(struct decoder_block *block, int mode) { block->attn_mode = mode; }
#endif
#ifdef DECODER_BLOCK_T512_PROJ_AB
int decoder_block_set_t512_proj(struct decoder_block *block, int mode) {
    if (mode < 0 || mode >= DECODER_BLOCK_T512_PROJ_MODES) return DECODER_BLOCK_ARGUMENT;
    block->t512_proj_mode = mode;
    return DECODER_BLOCK_OK;
}

void decoder_block_t512_proj_profile(const struct decoder_block *block, struct decoder_block_response *reply) {
    reply->proj_packs = block->proj_packs;
    reply->proj_narrow = block->proj_narrow;
}
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
int decoder_block_set_t512_swiglu(struct decoder_block *block, int mode) {
    if (mode < 0 || mode >= DECODER_BLOCK_T512_SWIGLU_MODES) return DECODER_BLOCK_ARGUMENT;
    block->t512_swiglu_mode = mode;
    return DECODER_BLOCK_OK;
}
#endif
#ifdef DECODER_BLOCK_ATTN_AUDIT
const float *decoder_block_audit(const struct decoder_block *block) { return block->audit; }

static void worst(float *slot, float value) {
    if (!(value <= *slot)) *slot = value;  // keeps NaN visible
}

static float relative(const float *got, const float *want, unsigned n) {
    double diff = 0, norm = 0;
    for (unsigned i = 0; i < n; ++i) {
        diff += ((double)got[i] - want[i]) * ((double)got[i] - want[i]);
        norm += (double)want[i] * want[i];
    }
    return (float)sqrt(norm > 0 ? diff / norm : diff);
}

// Recomputes one head in scalar from the same query and KV and records the differences.
// `score` holds the candidate's exponentials and `att` its quotient.
static void audit_head(struct decoder_block *b, int h, unsigned last, const float *raw_score,
                       float sum, const float *att) {
    const int offset = h / 7 * D;
    float max = -1e30f, ref_sum = 0, ref_att[D] = {0}, av_only[D] = {0};
    for (unsigned p = 0; p <= last; ++p) {
        const float *k = (p < b->length ? b->key[p] : b->next_key[p - b->length]) + offset;
        float dot = 0;
        for (int d = 0; d < D; ++d) dot += b->query[h * D + d] * k[d];
        b->ref_score[p] = dot * 0.125f;
        if (b->ref_score[p] > max) max = b->ref_score[p];
        worst(&b->audit[DECODER_BLOCK_AUDIT_QK_ABS], fabsf(raw_score[p] - b->ref_score[p]));
    }
    worst(&b->audit[DECODER_BLOCK_AUDIT_QK_REL], relative(raw_score, b->ref_score, last + 1));
    for (unsigned p = 0; p <= last; ++p) {
        b->ref_score[p] = expf(b->ref_score[p] - max);
        ref_sum += b->ref_score[p];
    }
    for (unsigned p = 0; p <= last; ++p) {
        const float *v = (p < b->length ? b->value[p] : b->next_value[p - b->length]) + offset;
        worst(&b->audit[DECODER_BLOCK_AUDIT_PROB_ABS], fabsf(b->score[p] / sum - b->ref_score[p] / ref_sum));
        for (int d = 0; d < D; ++d) {
            ref_att[d] += b->ref_score[p] * v[d];
            av_only[d] += b->score[p] * v[d];
        }
    }
    for (int d = 0; d < D; ++d) {
        ref_att[d] /= ref_sum;
        av_only[d] /= sum;
    }
    worst(&b->audit[DECODER_BLOCK_AUDIT_AV_REL], relative(att, av_only, D));
    worst(&b->audit[DECODER_BLOCK_AUDIT_ATT_REL], relative(att, ref_att, D));
}
#endif

int decoder_block_create(const void *weight, const void *constants, struct decoder_block **out) {
    const int8_t *bytes = weight;
    const float *cf = constants;
    if (((uintptr_t)weight & 127) || ((uintptr_t)constants & 3)) return DECODER_BLOCK_ARGUMENT;
    struct decoder_block *b = memalign(128, sizeof(*b));
    if (!b) return DECODER_BLOCK_RESOURCE;
    for (int i = 0; i < PROJECTIONS; ++i) {
        const int width = widths[i], count = outputs[i];
        b->w[i] = bytes;
        b->scale[i] = (const float *)(bytes + count * width);
        for (int n = 0; n < count; ++n) {
            float d = b->scale[i][n];
            if (!isfinite(d) || d < 0) goto invalid;
            for (int k = 0; k < width; ++k) {
                int w = bytes[n * width + k];
                if (w == -128 || (d == 0 && w != 0)) goto invalid;
            }
        }
        bytes += count * (width + 4);
    }
    for (size_t i = 0; i < DECODER_BLOCK_CONSTANT_BYTES / 4; ++i)
        if (!isfinite(cf[i])) goto invalid;
    b->norm1 = cf;
    b->norm2 = cf + H;
    b->bq = cf + 2 * H;
    b->bk = cf + 3 * H;
    b->bv = b->bk + V;
    b->rope = b->bv + V;
    b->length = 0;
#ifdef DECODER_BLOCK_T512_ATTN_AB
    b->t512_attn_mode = DECODER_BLOCK_T512_ATTN_ROW;
#endif
#ifdef DECODER_BLOCK_T512_NORM_AB
    b->t512_norm_mode = 0;
#endif
#ifdef DECODER_BLOCK_T512_QK16_AB
    b->t512_qk16_mode = 0;
#endif
#ifdef DECODER_BLOCK_T512_PROJ_AB
    b->t512_proj_mode = DECODER_BLOCK_T512_PROJ_32;
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
    b->t512_swiglu_mode = DECODER_BLOCK_SWIGLU_SCALAR;
#endif
#ifdef DECODER_BLOCK_FF_AB
    b->ff_parts = 1;
#endif
#ifdef DECODER_BLOCK_PF_AB
    b->pf_block = 1;
#endif
#ifdef DECODER_BLOCK_MT_AB
    b->gate_up_parts = b->down_parts = 1;
#endif
#ifdef DECODER_BLOCK_MT
    if (decoder_block_pool_start(&b->pool, POOL_THREADS)) {
        free(b);
        return DECODER_BLOCK_RESOURCE;
    }
#endif
#ifdef DECODER_BLOCK_HMX
    if (decoder_hmx_create(b->w, widths, outputs, PROJECTIONS, &b->hmx)) {
#ifdef DECODER_BLOCK_MT
        decoder_block_pool_stop(&b->pool);
#endif
        free(b);
        return DECODER_BLOCK_RESOURCE;
    }
#endif
    *out = b;
    return DECODER_BLOCK_OK;
invalid:
    free(b);
    return DECODER_BLOCK_FORMAT;
}

void decoder_block_destroy(struct decoder_block *block) {
#ifdef DECODER_BLOCK_HMX
    decoder_hmx_destroy(block->hmx);
#endif
#ifdef DECODER_BLOCK_MT
    decoder_block_pool_stop(&block->pool);
#endif
    free(block);
}
#ifdef DECODER_BLOCK_PF_AB
int decoder_block_set_prefill_block(struct decoder_block *block, int tokens) {
    if (tokens != 1 && tokens != 8 && tokens != 32) return DECODER_BLOCK_ARGUMENT;
    block->pf_block = tokens;
    return DECODER_BLOCK_OK;
}
#endif
#ifdef DECODER_BLOCK_MT_AB
int decoder_block_set_workers(struct decoder_block *block, int gate_up, int down) {
    if ((gate_up != 1 && gate_up != 2 && gate_up != 4) || (down != 1 && down != 2 && down != 4))
        return DECODER_BLOCK_ARGUMENT;
    block->gate_up_parts = gate_up;
    block->down_parts = down;
    return DECODER_BLOCK_OK;
}
#endif
unsigned decoder_block_length(const struct decoder_block *block) { return block->length; }

int decoder_block_reset(struct decoder_block *block, unsigned length) {
    if (length > block->length) return DECODER_BLOCK_ARGUMENT;
    block->length = length;
    return DECODER_BLOCK_OK;
}

void decoder_block_export(const struct decoder_block *block, float *key, float *value) {
    memcpy(key, block->key, block->length * sizeof(block->key[0]));
    memcpy(value, block->value, block->length * sizeof(block->value[0]));
}

static int quantize(struct decoder_block *b, const float *x, int width, float *scale) {
    const uint32_t bits = decoder_quant_amax(x, width);
    if (bits == UINT32_MAX) return DECODER_BLOCK_BLOCK_NUMERIC;
    DECODER_BLOCK_QNT_VALUES(x, bits, width, b->aq, scale);
    return DECODER_BLOCK_OK;
}

#ifdef DECODER_BLOCK_HMX
// Calls with fewer output values than this keep the tail on the calling thread.
enum { HMX_TAIL_PARALLEL_VALUES = 4096 };

static int hmx_project(struct decoder_block *b, int op, const int16_t *aq, int tokens, const float *a_scales,
                       float *y, int stride, unsigned options) {
    const int count = outputs[op];
    int parts = 1;
#ifdef DECODER_BLOCK_MT
    if (tokens * count >= HMX_TAIL_PARALLEL_VALUES) parts = GATE_UP_PARTS(b);
#endif
#ifdef DECODER_BLOCK_T512_PROJECTION
    // The narrow plane must be usable by every exact-scaling worker, including each row's tail.
    if ((((uintptr_t)b->scale[op] | (uintptr_t)y) & 127) || stride % 32 || count % (32 * parts))
        options &= ~DECODER_HMX_NARROW;
#endif
    const int64_t *sum;
    if (decoder_hmx_dot(b->hmx, op, aq, tokens, options, &sum)) return DECODER_BLOCK_RESOURCE;
#ifdef DECODER_BLOCK_T512_PROJ_AB
    b->proj_packs += !(options & DECODER_HMX_REUSE_PACK);
    b->proj_narrow += sum == NULL;
#endif
#ifdef DECODER_BLOCK_PROFILE
    const struct decoder_hmx_ticks *ticks = decoder_hmx_last_ticks(b->hmx);
    b->ticks[DECODER_BLOCK_SEG_PROJ_PACK] += ticks->pack;
    b->ticks[DECODER_BLOCK_SEG_PROJ_MOVE] += ticks->move;
    b->ticks[DECODER_BLOCK_SEG_PROJ_HMX] += ticks->hmx;
    b->ticks[DECODER_BLOCK_SEG_PROJ_CLEAR] += ticks->clear;
    b->ticks[DECODER_BLOCK_SEG_PROJ_READBACK] += ticks->readback;
    const uint64_t tail_start = HAP_perf_get_qtimer_count();
#endif
    int nonfinite[DECODER_BLOCK_MT_MAX] = {0};
    const struct decoder_block_tail tail = {sum, decoder_hmx_sums_int32(b->hmx), b->scale[op], a_scales, y,
                                           tokens, count, stride, nonfinite};
    const struct decoder_block_job job = {.parts = parts, .tail = &tail};
#ifdef DECODER_BLOCK_MT
    if (parts > 1)
        decoder_block_pool_run(&b->pool, &job, b->low, b->high);
    else
#endif
        decoder_block_part_run(&job, 0, b->low, b->high);
    for (int i = 0; i < DECODER_BLOCK_MT_MAX; ++i)
        if (nonfinite[i]) return DECODER_BLOCK_LINEAR_NUMERIC;
#ifdef DECODER_BLOCK_PROFILE
    b->ticks[DECODER_BLOCK_SEG_PROJ_TAIL] += HAP_perf_get_qtimer_count() - tail_start;
#endif
    return DECODER_BLOCK_OK;
}
#endif

static int project(struct decoder_block *b, int op, float scale, float *y) {
    const int width = widths[op], count = outputs[op];
#ifdef DECODER_BLOCK_HMX
    (void)width;
    return hmx_project(b, op, b->aq, 1, &scale, y, count, 0);
#else
#ifdef DECODER_BLOCK_MT
    const int parts = op == GATE || op == UP ? GATE_UP_PARTS(b) : op == DOWN ? DOWN_PARTS(b) : 1;
    if (parts > 1) {
        const struct decoder_block_job job = {b->w[op], b->aq, b->scale[op], scale, width, count, parts, b->sum, y
#ifdef DECODER_BLOCK_PFB
                                   , 0, NULL, 0
#endif
#ifdef DECODER_BLOCK_FF
                                   , NULL
#endif
#if DECODER_BLOCK_ATTN_WORKERS > 1
                                   , NULL
#endif
        };
        decoder_block_pool_run(&b->pool, &job, b->low, b->high);
    } else
#endif
    {
        // decoder_linear_dot uses two INT32 byte planes and combines them into INT64.
        decoder_linear_dot(b->w[op], b->aq, width, count, b->low, b->high, b->sum, 0, 0, b->w[op] + width * count);
        decoder_scale_output(b->sum, b->scale[op], scale, count, y);
    }
    for (int n = 0; n < count; ++n)
        if (!isfinite(y[n])) return DECODER_BLOCK_LINEAR_NUMERIC;
    return DECODER_BLOCK_OK;
#endif
}

#ifdef DECODER_BLOCK_FF_AB
int decoder_block_set_ffn_parts(struct decoder_block *block, int parts) {
    if (parts != 1 && parts != DECODER_BLOCK_WORKERS) return DECODER_BLOCK_ARGUMENT;
    block->ff_parts = parts;
    return DECODER_BLOCK_OK;
}
#endif
#ifdef DECODER_BLOCK_FF
static void ff_dispatch(struct decoder_block *b, const struct decoder_block_ff *ff) {
    const struct decoder_block_job job = {.parts = FF_PARTS(b), .ff = ff};
    decoder_block_pool_run(&b->pool, &job, b->low, b->high);
}
#endif
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
struct decoder_block_ffn_tile_context {
    struct decoder_block *block;
    const float *a_scales;
    int tokens, use_narrow, swiglu_mode;
#ifdef DECODER_BLOCK_PROFILE
    uint64_t worker_ticks, tail_ticks;
#endif
};

static int ffn_tile_consume(void *context, int output_offset, int tokens,
                            const int64_t *gate_sums, const int64_t *up_sums,
                            const int32_t *gate_sums32, const int32_t *up_sums32,
                            const uint8_t *gate_narrow_safe, const uint8_t *up_narrow_safe) {
    struct decoder_block_ffn_tile_context *tile_context = context;
    struct decoder_block *b = tile_context->block;
    if (tokens != tile_context->tokens || output_offset < 0 || output_offset + 32 > F)
        return DECODER_BLOCK_ARGUMENT;
#ifdef DECODER_BLOCK_PROFILE
    const uint64_t tail_start = HAP_perf_get_qtimer_count();
#endif
    const int scale_status = decoder_block_scale_ffn_tile(
        gate_sums, up_sums, gate_sums32, up_sums32, gate_narrow_safe, up_narrow_safe,
        tile_context->use_narrow, tokens, output_offset, b->scale[GATE], b->scale[UP],
        tile_context->a_scales, b->ffn_tile_gate, b->ffn_tile_up);
    if (scale_status) return scale_status > 0 ? DECODER_BLOCK_LINEAR_NUMERIC : DECODER_BLOCK_ARGUMENT;
#ifdef DECODER_BLOCK_PROFILE
    tile_context->tail_ticks += HAP_perf_get_qtimer_count() - tail_start;
    uint64_t calls[DECODER_BLOCK_FFN_WORKERS * DECODER_BLOCK_EXP_KINDS] = {0};
    uint64_t skippable[DECODER_BLOCK_FFN_WORKERS * DECODER_BLOCK_EXP_KINDS] = {0};
#endif
    memset(b->ffn_tile_status, 0, sizeof(b->ffn_tile_status));
    const struct decoder_block_ffn_tile ff_tile = {
        .tokens = tokens,
        .output_offset = output_offset,
        .swiglu_mode = tile_context->swiglu_mode,
        .gate_tile = b->ffn_tile_gate,
        .up_tile = b->ffn_tile_up,
        .z = b->pf_z[0],
        .amax_bits = b->ffn_tile_amax,
        .status = b->ffn_tile_status,
        .scratch = &b->swiglu_scratch[0][0],
        .scratch_stride = F / 2,
#ifdef DECODER_BLOCK_PROFILE
        .exp_calls = calls,
        .exp_skippable = skippable,
#endif
    };
    const struct decoder_block_job job = {.parts = DECODER_BLOCK_FFN_WORKERS, .ffn_tile = &ff_tile};
#ifdef DECODER_BLOCK_PROFILE
    const uint64_t worker_start = HAP_perf_get_qtimer_count();
#endif
    decoder_block_pool_run(&b->pool, &job, b->low, b->high);
#ifdef DECODER_BLOCK_PROFILE
    tile_context->worker_ticks += HAP_perf_get_qtimer_count() - worker_start;
    for (int part = 0; part < DECODER_BLOCK_FFN_WORKERS; ++part)
        for (int kind = 0; kind < DECODER_BLOCK_EXP_KINDS; ++kind) {
            b->exp_calls[kind] += calls[part * DECODER_BLOCK_EXP_KINDS + kind];
            b->exp_skippable[kind] += skippable[part * DECODER_BLOCK_EXP_KINDS + kind];
        }
#endif
    for (int part = 0; part < DECODER_BLOCK_FFN_WORKERS; ++part)
        if (b->ffn_tile_status[part]) return DECODER_BLOCK_BLOCK_NUMERIC;
    return DECODER_BLOCK_OK;
}

static int ffn_tile_fuse(struct decoder_block *b, int tokens, unsigned projection_options) {
    memset(b->ffn_tile_amax, 0, (size_t)tokens * sizeof(b->ffn_tile_amax[0]));
    struct decoder_block_ffn_tile_context context = {
        .block = b, .a_scales = b->pf_scale, .tokens = tokens,
        .use_narrow = (projection_options & DECODER_HMX_NARROW) != 0,
        .swiglu_mode = SWIGLU_MODE(b),
#ifdef DECODER_BLOCK_PROFILE
        .worker_ticks = 0, .tail_ticks = 0,
#endif
    };
#ifdef DECODER_BLOCK_PROFILE
    const uint64_t start = b->mark;
#endif
    if (decoder_hmx_gate_up_begin(b->hmx, GATE, UP, b->pf_aq, tokens))
        return DECODER_BLOCK_RESOURCE;
    int status;
    do {
        int output_offset;
        const int64_t *gate_sums, *up_sums;
        const int32_t *gate_sums32, *up_sums32;
        const uint8_t *gate_narrow_safe, *up_narrow_safe;
        status = decoder_hmx_gate_up_next(b->hmx, &output_offset, &gate_sums, &up_sums,
                                          &gate_sums32, &up_sums32,
                                          &gate_narrow_safe, &up_narrow_safe);
        if (status > 0) break;
        if (status < 0) {
            decoder_hmx_gate_up_end(b->hmx);
            return DECODER_BLOCK_RESOURCE;
        }
        status = ffn_tile_consume(&context, output_offset, tokens, gate_sums, up_sums,
                                  gate_sums32, up_sums32, gate_narrow_safe, up_narrow_safe);
        if (status) {
            decoder_hmx_gate_up_end(b->hmx);
            return status;
        }
    } while (1);
    decoder_hmx_gate_up_end(b->hmx);
    for (int token = 0; token < tokens; ++token)
        if (b->ffn_tile_amax[token] == UINT32_MAX) return DECODER_BLOCK_BLOCK_NUMERIC;
#ifdef DECODER_BLOCK_PROFILE
    const uint64_t fused_end = HAP_perf_get_qtimer_count();
    const struct decoder_hmx_ticks *ticks = decoder_hmx_last_ticks(b->hmx);
    if (context.worker_ticks > fused_end - start) return DECODER_BLOCK_RESOURCE;
    // Partition the fused wall interval; projection ticks below are nested diagnostics, not additive segments.
    b->ticks[DECODER_BLOCK_SEG_GATE_UP] += fused_end - start - context.worker_ticks;
    b->ticks[DECODER_BLOCK_SEG_SWIGLU] += context.worker_ticks;
    b->ticks[DECODER_BLOCK_SEG_PROJ_PACK] += ticks->pack;
    b->ticks[DECODER_BLOCK_SEG_PROJ_MOVE] += ticks->move;
    b->ticks[DECODER_BLOCK_SEG_PROJ_HMX] += ticks->hmx;
    b->ticks[DECODER_BLOCK_SEG_PROJ_CLEAR] += ticks->clear;
    b->ticks[DECODER_BLOCK_SEG_PROJ_READBACK] += ticks->readback;
    b->ticks[DECODER_BLOCK_SEG_PROJ_TAIL] += context.tail_ticks;
    b->mark = fused_end;
    const uint64_t quant_start = HAP_perf_get_qtimer_count();
#endif
    const struct decoder_block_ff quant = {
        .phase = DECODER_BLOCK_FF_QUANTIZE_TOKENS,
        .tokens = tokens,
        .z = b->pf_z[0],
        .aq = b->pf_aq,
        .scale = b->pf_scale,
        .bits = b->ffn_tile_amax,
#ifdef DECODER_BLOCK_SWIGLU_HVX_ENABLED
        .swiglu_mode = context.swiglu_mode,
        .swiglu_scratch = &b->swiglu_scratch[0][0],
#endif
    };
    const struct decoder_block_job quant_job = {
        .parts = DECODER_BLOCK_FFN_WORKERS,
        .ff = &quant,
    };
    decoder_block_pool_run(&b->pool, &quant_job, b->low, b->high);
#ifdef DECODER_BLOCK_PROFILE
    const uint64_t quant_end = HAP_perf_get_qtimer_count();
    b->ticks[DECODER_BLOCK_SEG_DOWN_QUANT] += quant_end - quant_start;
    b->mark = quant_end;
#endif
    return DECODER_BLOCK_OK;
}
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
const uint32_t *decoder_block_ffn_audit(const struct decoder_block *block) { return block->ff_counters; }

// Recomputes one token on this thread from the gate values saved before the split.
static void ff_audit(struct decoder_block *b, float *gate, const float *u, const float *z,
                     const int16_t *aq, float scale) {
    float want;
    for (int i = 0; i < F; ++i) gate[i] = gate[i] / (1.0f + expf(-gate[i])) * u[i];
    const uint32_t bits = decoder_quant_amax(gate, F);
    ++b->ff_counters[DECODER_BLOCK_FF_CHECKED];
    if (bits == UINT32_MAX) {
        ++b->ff_counters[DECODER_BLOCK_FF_MISMATCH];  // the split path accepted a non-finite row
        return;
    }
    DECODER_BLOCK_QNT_VALUES(gate, bits, F, b->ff_shadow_aq, &want);
    if (memcmp(gate, z, F * sizeof(float)) || memcmp(b->ff_shadow_aq, aq, F * sizeof(int16_t)) ||
        memcmp(&want, &scale, sizeof(float)))
        ++b->ff_counters[DECODER_BLOCK_FF_MISMATCH];
    if (want == 0.0f) ++b->ff_counters[DECODER_BLOCK_FF_ZERO_SCALE];
    else if (want < 1.17549435e-38f) ++b->ff_counters[DECODER_BLOCK_FF_SUBNORMAL_SCALE];
}
#endif

static void rope(float *row, int width, const float *table) {
    for (int h = 0; h < width; h += D) {
        for (int i = 0; i < D / 2; ++i) {
            const int a = h + i, c = a + D / 2;
            const float x = row[a], y = row[c];
            row[a] = x * table[i] - y * table[i + D / 2];
            row[c] = x * table[i + D / 2] + y * table[i];
        }
    }
}

#if DECODER_BLOCK_ATTN_WORKERS > 1
static int attend_split(struct decoder_block *b, const float *query, float *att, unsigned n,
                         unsigned rows, int panel_mode, float *qk16_scores) {
#ifndef DECODER_BLOCK_T512_QK16_ENABLED
    (void)qk16_scores;
#endif
#ifndef DECODER_BLOCK_T512_ATTN
    (void)rows;
    (void)panel_mode;
#endif
#ifdef DECODER_BLOCK_PROFILE
    uint64_t calls[DECODER_BLOCK_MT_MAX * DECODER_BLOCK_EXP_KINDS] = {0};
    uint64_t skippable[DECODER_BLOCK_MT_MAX * DECODER_BLOCK_EXP_KINDS] = {0};
#endif
#ifdef DECODER_BLOCK_T512_NORM_AB
    uint64_t norm_ticks[DECODER_BLOCK_ATTN_WORKERS] = {0};
#endif
#ifdef DECODER_BLOCK_T512_AV16_TIMING
    uint64_t av16_worker_ticks[DECODER_BLOCK_ATTN_WORKERS][2] = {{0}};
#endif
    const struct decoder_block_attn split = {
        .query = query, .key = b->key[0], .fresh_key = b->next_key[0],
        .value = b->value[0], .fresh_value = b->next_value[0], .n_old = b->length, .n = n,
        .prefetch = ATTN_MODE(b) == DECODER_BLOCK_ATTN_VECTOR_PREFETCH, .score = b->split_score[0],
        .att = att, .status = b->split_status,
#ifdef DECODER_BLOCK_T512_QK16_ENABLED
        .qk16_scores = qk16_scores,
#endif
#ifdef DECODER_BLOCK_T512_AV16_ENABLED
        .av16_values = b->av16_values, .av16_scales = b->av16_scales,
#endif
#ifdef DECODER_BLOCK_T512_AV16_HMX
        .av16_sums = decoder_hmx_av16_sums(b->hmx),
        .av16_probability = decoder_hmx_av16_probability(b->hmx),
#endif
#ifdef DECODER_BLOCK_T512_AV16_TIMING
        .av16_worker_ticks = av16_worker_ticks[0],
#endif
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
        .av16_detail = b->av16_detail[0],
#endif
#ifdef DECODER_BLOCK_T512_NORM_AB
        .normalize_hvx = panel_mode != DECODER_BLOCK_T512_ATTN_ROW && b->t512_norm_mode,
        .norm_ticks = panel_mode != DECODER_BLOCK_T512_ATTN_ROW ? norm_ticks : NULL,
#elif defined(DECODER_BLOCK_T512_ATTN_RECIP)
        .normalize_hvx = panel_mode != DECODER_BLOCK_T512_ATTN_ROW,
#endif
#ifdef DECODER_BLOCK_T512_SOFTMAX_HVX
        .softmax_scratch = panel_mode != DECODER_BLOCK_T512_ATTN_ROW ? b->softmax_scratch[0] : NULL,
#endif
#ifdef DECODER_BLOCK_PROFILE
        .exp_calls = calls, .exp_skippable = skippable,
#endif
#ifdef DECODER_BLOCK_T512_ATTN
        .rows = rows,
        .pair_score = panel_mode == DECODER_BLOCK_T512_ATTN_PAIR ? b->pair_score[0] : NULL,
        .quad_score = panel_mode == DECODER_BLOCK_T512_ATTN_QUAD ? b->quad_score[0][0] : NULL,
#ifdef DECODER_BLOCK_T512_ATTN_OCT_ENABLED
        .oct_score = panel_mode == DECODER_BLOCK_T512_ATTN_OCT ? b->oct_score[0][0] : NULL,
#else
        .oct_score = NULL,
#endif
#endif
    };
    const struct decoder_block_job job = {
        .parts = DECODER_BLOCK_ATTN_WORKERS, .attn = &split,
#ifdef DECODER_BLOCK_T512_PROFILE_AB
        .attn_wait_ticks = &b->attn_wait_ticks,
#endif
    };
#ifdef DECODER_BLOCK_T512_PROFILE_AB
    ++b->attn_jobs;
#endif
#ifdef DECODER_BLOCK_T512_AV16_TIMING
    const uint64_t av16_worker_start = qk16_scores ? HAP_perf_get_qtimer_count() : 0;
#endif
    decoder_block_pool_run(&b->pool, &job, b->low, b->high);
#ifdef DECODER_BLOCK_T512_AV16_TIMING
    if (qk16_scores) {
        b->ticks[DECODER_BLOCK_SEG_AV16_WORKER_WALL] += HAP_perf_get_qtimer_count() - av16_worker_start;
        for (int i = 0; i < DECODER_BLOCK_ATTN_WORKERS; ++i) {
            b->ticks[DECODER_BLOCK_SEG_AV16_SOFTMAX_WORKERS] += av16_worker_ticks[i][0];
            b->ticks[DECODER_BLOCK_SEG_AV16_P16_WORKERS] += av16_worker_ticks[i][1];
        }
    }
#endif
#ifdef DECODER_BLOCK_T512_NORM_AB
    for (int i = 0; i < DECODER_BLOCK_ATTN_WORKERS; ++i)
        b->ticks[DECODER_BLOCK_SEG_ATTN_NORM_WORKERS] += norm_ticks[i];
#endif
#ifdef DECODER_BLOCK_PROFILE
    for (int i = 0; i < DECODER_BLOCK_ATTN_WORKERS; ++i)
        for (int k = 0; k < DECODER_BLOCK_EXP_KINDS; ++k) {
            b->exp_calls[k] += calls[i * DECODER_BLOCK_EXP_KINDS + k];
            b->exp_skippable[k] += skippable[i * DECODER_BLOCK_EXP_KINDS + k];
        }
#endif
    LAP(b, DECODER_BLOCK_SEG_QK);
    for (int i = 0; i < DECODER_BLOCK_ATTN_WORKERS; ++i)
        if (b->split_status[i]) return b->split_status[i];
    return DECODER_BLOCK_OK;
}
#endif

static int attend(struct decoder_block *b, unsigned last) {
#if DECODER_BLOCK_ATTN_WORKERS > 1
    if (last + 1 >= DECODER_BLOCK_ATTN_PARALLEL_ROWS)
        return attend_split(b, b->query, b->att, last + 1, 1, 0, NULL);
#endif
    for (int h = 0; h < H / D; ++h) {
        const int offset = h / 7 * D;
        float max = -1e30f;
#ifdef DECODER_BLOCK_ATTN_HVX
        const int mode = ATTN_MODE(b);
        if (mode != DECODER_BLOCK_ATTN_SCALAR)
            max = decoder_block_qk_hvx(b->query + h * D, b->key[0], b->next_key[0], b->length, last + 1,
                            offset, b->score, mode == DECODER_BLOCK_ATTN_VECTOR_PREFETCH);
        else
#endif
        for (unsigned p = 0; p <= last; ++p) {
            const float *k = (p < b->length ? b->key[p] : b->next_key[p - b->length]) + offset;
            float dot = 0;
            for (int d = 0; d < D; ++d) dot += b->query[h * D + d] * k[d];
            b->score[p] = dot * 0.125f;
            if (b->score[p] > max) max = b->score[p];
        }
        LAP(b, DECODER_BLOCK_SEG_QK);
#ifdef DECODER_BLOCK_ATTN_AUDIT
        memcpy(b->raw_score, b->score, (last + 1) * sizeof(float));
#endif
        float sum = 0;
        for (unsigned p = 0; p <= last; ++p) {
#ifdef DECODER_BLOCK_PROFILE
            DECODER_BLOCK_EXP_COUNT(b->exp_calls, b->exp_skippable, DECODER_BLOCK_EXP_SOFTMAX, b->score[p] - max);
#endif
            b->score[p] = expf(b->score[p] - max);
            sum += b->score[p];
        }
        if (sum <= 0 || !isfinite(sum)) return DECODER_BLOCK_BLOCK_NUMERIC;
        LAP(b, DECODER_BLOCK_SEG_SOFTMAX);
        float *att = b->att + h * D;
        for (int d = 0; d < D; ++d) att[d] = 0;
#ifdef DECODER_BLOCK_ATTN_HVX
        if (mode != DECODER_BLOCK_ATTN_SCALAR)
            decoder_block_av_hvx(b->value[0], b->next_value[0], b->length, last + 1, offset, b->score, att,
                      mode == DECODER_BLOCK_ATTN_VECTOR_PREFETCH);
        else
#endif
        // Read each KV row once in contiguous order. Every lane still sums p in ascending order.
        for (unsigned p = 0; p <= last; ++p) {
            const float *v = (p < b->length ? b->value[p] : b->next_value[p - b->length]) + offset;
            const float weight = b->score[p];
            for (int d = 0; d < D; ++d) att[d] += weight * v[d];
        }
        for (int d = 0; d < D; ++d) att[d] /= sum;
        LAP(b, DECODER_BLOCK_SEG_AV);
#ifdef DECODER_BLOCK_ATTN_AUDIT
        audit_head(b, h, last, b->raw_score, sum, att);
#endif
    }
    return DECODER_BLOCK_OK;
}

static int row(struct decoder_block *b, unsigned t, const float *x) {
    int rc;
    float scale;
    float *k = b->next_key[t], *v = b->next_value[t], *y = b->next_y[t];
    decoder_block_norm(x, b->norm1, b->x);
    if ((rc = quantize(b, b->x, H, &scale))) return rc;
    LAP(b, DECODER_BLOCK_SEG_QKV_PREP);
    if ((rc = project(b, Q, scale, b->query)) ||
        (rc = project(b, K, scale, k)) ||
        (rc = project(b, V_PROJ, scale, v))) return rc;
    LAP(b, DECODER_BLOCK_SEG_QKV_LINEAR);
    for (int i = 0; i < H; ++i) b->query[i] += b->bq[i];
    for (int i = 0; i < V; ++i) {
        k[i] += b->bk[i];
        v[i] += b->bv[i];
    }
    const float *table = b->rope + (b->length + t) * D;
    rope(b->query, H, table);
    rope(k, V, table);
    for (int i = 0; i < V; ++i)
        if (!isfinite(k[i]) || !isfinite(v[i])) return DECODER_BLOCK_BLOCK_NUMERIC;
    LAP(b, DECODER_BLOCK_SEG_BIAS_ROPE);
    if ((rc = attend(b, b->length + t))) return rc;
    memcpy(b->x, b->att, sizeof(b->x));
    if ((rc = quantize(b, b->x, H, &scale))) return rc;
    LAP(b, DECODER_BLOCK_SEG_O_QUANT);
    if ((rc = project(b, O, scale, b->residual))) return rc;
    for (int i = 0; i < H; ++i) b->residual[i] += x[i];
    LAP(b, DECODER_BLOCK_SEG_O);
    decoder_block_norm(b->residual, b->norm2, b->x);
    if ((rc = quantize(b, b->x, H, &scale))) return rc;
    LAP(b, DECODER_BLOCK_SEG_FFN_PREP);
    if ((rc = project(b, GATE, scale, b->z)) ||
        (rc = project(b, UP, scale, b->u))) return rc;
    LAP(b, DECODER_BLOCK_SEG_GATE_UP);
#if defined(DECODER_BLOCK_FF) && defined(DECODER_BLOCK_FFN_DECODE)
    if (FF_PARTS(b) > 1) {
#ifdef DECODER_BLOCK_PROFILE
        uint64_t calls[DECODER_BLOCK_MT_MAX * DECODER_BLOCK_EXP_KINDS] = {0};
        uint64_t skippable[DECODER_BLOCK_MT_MAX * DECODER_BLOCK_EXP_KINDS] = {0};
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
        memcpy(b->ff_shadow_z[0], b->z, sizeof(b->z));
#endif
        struct decoder_block_ff ff = {DECODER_BLOCK_FF_SWIGLU, 1, b->z, b->u, b->aq, b->ff_scale, b->ff_bits
#ifdef DECODER_BLOCK_SWIGLU_HVX_ENABLED
                                      , SWIGLU_MODE(b) == DECODER_BLOCK_SWIGLU_RECIP
                                            ? DECODER_BLOCK_SWIGLU_EXP : SWIGLU_MODE(b), b->swiglu_scratch[0]
#endif
#ifdef DECODER_BLOCK_PROFILE
                                      , calls, skippable
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
                                      , NULL
#endif
        };
        ff_dispatch(b, &ff);
#ifdef DECODER_BLOCK_PROFILE
        for (int i = 0; i < FF_PARTS(b); ++i)
            for (int k = 0; k < DECODER_BLOCK_EXP_KINDS; ++k) {
                b->exp_calls[k] += calls[i * DECODER_BLOCK_EXP_KINDS + k];
                b->exp_skippable[k] += skippable[i * DECODER_BLOCK_EXP_KINDS + k];
            }
#endif
        // Magnitude order equals bit order, and the non-finite marker is the largest value.
        for (int part = 1; part < FF_PARTS(b); ++part)
            if (b->ff_bits[part] > b->ff_bits[0]) b->ff_bits[0] = b->ff_bits[part];
        if (b->ff_bits[0] == UINT32_MAX) return DECODER_BLOCK_BLOCK_NUMERIC;
        ff.phase = DECODER_BLOCK_FF_QUANTIZE;
        ff_dispatch(b, &ff);
        scale = b->ff_scale[0];
#ifdef DECODER_BLOCK_FF_AUDIT
        ff_audit(b, b->ff_shadow_z[0], b->u, b->z, b->aq, scale);
#endif
        LAP(b, DECODER_BLOCK_SEG_SWIGLU);
    } else
#endif
    {
        for (int i = 0; i < F; ++i) {
#ifdef DECODER_BLOCK_PROFILE
            DECODER_BLOCK_EXP_COUNT(b->exp_calls, b->exp_skippable, DECODER_BLOCK_EXP_SWIGLU, -b->z[i]);
#endif
            b->z[i] = b->z[i] / (1.0f + expf(-b->z[i])) * b->u[i];
        }
        LAP(b, DECODER_BLOCK_SEG_SWIGLU);
        if ((rc = quantize(b, b->z, F, &scale))) return rc;
        LAP(b, DECODER_BLOCK_SEG_DOWN_QUANT);
    }
    if ((rc = project(b, DOWN, scale, y))) return rc;
    LAP(b, DECODER_BLOCK_SEG_DOWN);
    {
        int bad = 0;
#ifdef DECODER_BLOCK_RES_EXACT
        const int status = decoder_residual_add_hvx(y, b->residual, H);
        if (status >= 0) bad = status;
        else
#endif
        for (int i = 0; i < H; ++i) {
            y[i] += b->residual[i];
            if (!isfinite(y[i])) { bad = 1; break; }
        }
        if (bad) return DECODER_BLOCK_BLOCK_NUMERIC;
    }
    LAP(b, DECODER_BLOCK_SEG_DOWN_RESIDUAL);
    return DECODER_BLOCK_OK;
}

#ifdef DECODER_BLOCK_PFB
// Quantizes `x` into token `i` of the block activation buffer.
static int block_quantize(struct decoder_block *b, const float *x, int width, int i) {
    const uint32_t bits = decoder_quant_amax(x, width);
    if (bits == UINT32_MAX) return DECODER_BLOCK_BLOCK_NUMERIC;
    DECODER_BLOCK_QNT_VALUES(x, bits, width, b->pf_aq + (size_t)i * width, &b->pf_scale[i]);
    return DECODER_BLOCK_OK;
}

static int block_project(struct decoder_block *b, int op, int tokens, float *y, int stride, unsigned options) {
#ifdef DECODER_BLOCK_HMX
    return hmx_project(b, op, b->pf_aq, tokens, b->pf_scale, y, stride, options);
#else
    (void)options;
    struct decoder_block_job job = {.w = b->w[op], .aq = b->pf_aq, .scale = b->scale[op], .width = widths[op],
                         .count = outputs[op], .parts = 1, .sum = b->sum, .y = y,
                         .tokens = tokens, .a_scales = b->pf_scale, .y_stride = stride};
#ifdef DECODER_BLOCK_MT
    job.parts = op == GATE || op == UP ? GATE_UP_PARTS(b) : op == DOWN ? DOWN_PARTS(b) : 1;
    if (job.parts > 1)
        decoder_block_pool_run(&b->pool, &job, b->low, b->high);
    else
#endif
        decoder_block_part_run(&job, 0, b->low, b->high);
    for (int t = 0; t < tokens; ++t)
        for (int n = 0; n < outputs[op]; ++n)
            if (!isfinite(y[(size_t)t * stride + n])) return DECODER_BLOCK_LINEAR_NUMERIC;
    return DECODER_BLOCK_OK;
#endif
}

static int block_prepare(struct decoder_block *b, int count, const float *x, const float *weight,
                         float *residual, float *scratch, int scratch_stride, int parallel) {
#ifdef DECODER_BLOCK_T512_PREP_WORKERS
    if (parallel) {
        int status[DECODER_BLOCK_MT_MAX];
        const struct decoder_block_prep prep = {
            .rows = count, .scratch_stride = scratch_stride, .input = x, .weight = weight,
            .residual = residual, .scratch = scratch, .scale = b->pf_scale, .aq = b->pf_aq, .status = status,
        };
        const struct decoder_block_job job = {.parts = DECODER_BLOCK_MT_MAX, .prep = &prep};
        decoder_block_pool_run(&b->pool, &job, b->low, b->high);
        for (int part = 0; part < job.parts; ++part)
            if (status[part]) return status[part];
        return DECODER_BLOCK_OK;
    }
#else
    (void)scratch;
    (void)scratch_stride;
    (void)parallel;
#endif
    for (int i = 0; i < count; ++i) {
        const size_t at = (size_t)i * H;
        const float *row_input = x + at;
        if (residual) {
            float *r = residual + at;
            for (int n = 0; n < H; ++n) r[n] += row_input[n];
            row_input = r;
        }
        decoder_block_norm(row_input, weight, b->x);
        const int rc = block_quantize(b, b->x, H, i);
        if (rc) return rc;
    }
    return DECODER_BLOCK_OK;
}

// Rows t0 .. t0 + count of the current call. Every token goes through the same operations as row().
static int block_rows(struct decoder_block *b, unsigned t0, int count, const float *x, int attention_mode,
                      unsigned projection_options, int parallel_prep, int t512) {
#ifndef DECODER_BLOCK_SWIGLU_HVX_ENABLED
    (void)t512;
#endif
    // The first projection of each group packs. Its consumers use the same untouched activation.
    const unsigned pack = projection_options & ~DECODER_HMX_REUSE_PACK;
#ifndef DECODER_BLOCK_T512_ATTN
    (void)attention_mode;
#endif
    // Q overwrites these rows after preparation. The scratch never aliases the quantized input.
    int rc = block_prepare(b, count, x, b->norm1, NULL, b->pf_query[0], H, parallel_prep);
    if (rc) return rc;
    LAP(b, DECODER_BLOCK_SEG_QKV_PREP);
    if ((rc = block_project(b, Q, count, b->pf_query[0], H, pack)) ||
        (rc = block_project(b, K, count, b->next_key[t0], V, projection_options)) ||
        (rc = block_project(b, V_PROJ, count, b->next_value[t0], V, projection_options))) return rc;
    LAP(b, DECODER_BLOCK_SEG_QKV_LINEAR);
#ifdef DECODER_BLOCK_T512_ROPE_PAR
    if (parallel_prep) {
        int status[DECODER_BLOCK_MT_MAX];
        const struct decoder_block_rope_job rope_job = {
            .rows = count, .query = b->pf_query[0], .key = b->next_key[t0], .value = b->next_value[t0],
            .bq = b->bq, .bk = b->bk, .bv = b->bv, .table = b->rope + (b->length + t0) * D, .status = status,
        };
        const struct decoder_block_job job = {.parts = DECODER_BLOCK_MT_MAX, .rope = &rope_job};
        decoder_block_pool_run(&b->pool, &job, b->low, b->high);
        for (int part = 0; part < job.parts; ++part)
            if (status[part]) return status[part];
    } else
#endif
    for (int i = 0; i < count; ++i) {
        float *k = b->next_key[t0 + i], *v = b->next_value[t0 + i], *query = b->pf_query[i];
        for (int n = 0; n < H; ++n) query[n] += b->bq[n];
        for (int n = 0; n < V; ++n) {
            k[n] += b->bk[n];
            v[n] += b->bv[n];
        }
        const float *table = b->rope + (b->length + t0 + i) * D;
        rope(query, H, table);
        rope(k, V, table);
        for (int n = 0; n < V; ++n)
            if (!isfinite(k[n]) || !isfinite(v[n])) return DECODER_BLOCK_BLOCK_NUMERIC;
    }
    LAP(b, DECODER_BLOCK_SEG_BIAS_ROPE);
    int first = count;
#ifdef DECODER_BLOCK_T512_ATTN
    float *qk16_scores = NULL;
    if (attention_mode != DECODER_BLOCK_T512_ATTN_ROW) {
        // Rows below the split threshold keep the same single-thread path.
        first = 0;
        while (first < count && b->length + t0 + first + 1 < DECODER_BLOCK_ATTN_PARALLEL_ROWS) ++first;
    }
#ifdef DECODER_BLOCK_T512_QK16_ENABLED
    if (t512 && count == DECODER_HMX_ROWS
#ifdef DECODER_BLOCK_T512_QK16_AB
        && b->t512_qk16_mode
#endif
    ) {
#ifdef DECODER_BLOCK_T512_AV16_TIMING
        const uint64_t av16_qk_start = HAP_perf_get_qtimer_count();
#endif
        rc = decoder_hmx_qk16(b->hmx, b->pf_query[0], b->next_key[0], t0, &qk16_scores);
        if (rc) return rc;
#ifdef DECODER_BLOCK_T512_AV16_TIMING
        b->ticks[DECODER_BLOCK_SEG_AV16_QK] += HAP_perf_get_qtimer_count() - av16_qk_start;
#endif
#ifdef DECODER_BLOCK_T512_AV16_ENABLED
        rc = decoder_hmx_av16_values(b->hmx, b->next_value[0], t0, &b->av16_values, &b->av16_scales);
        if (rc) return rc;
#endif
#ifdef DECODER_BLOCK_T512_QK16_AB
        const uint64_t *ticks = decoder_hmx_qk16_ticks(b->hmx);
        b->ticks[DECODER_BLOCK_SEG_QK16_KEY] += ticks[DECODER_HMX_QK_KEY];
        b->ticks[DECODER_BLOCK_SEG_QK16_QUERY] += ticks[DECODER_HMX_QK_QUERY];
        b->ticks[DECODER_BLOCK_SEG_QK16_HMX] += ticks[DECODER_HMX_QK_CORE];
        b->ticks[DECODER_BLOCK_SEG_QK16_RESTORE] += ticks[DECODER_HMX_QK_RESTORE];
#endif
        first = 0;
    }
#endif
#endif
    for (int i = 0; i < first; ++i) {
        // Attention for a token reads KV rows up to its own position only.
        memcpy(b->query, b->pf_query[i], sizeof(b->query));
        if ((rc = attend(b, b->length + t0 + i))) return rc;
        memcpy(b->x, b->att, sizeof(b->x));
        if ((rc = block_quantize(b, b->x, H, i))) return rc;
        LAP(b, DECODER_BLOCK_SEG_O_QUANT);
    }
#ifdef DECODER_BLOCK_T512_ATTN
    if (first < count) {
        // Each worker consumes and overwrites only its own Q heads.
        float *panel = b->pf_query[first];
        rc = attend_split(b, panel, panel, b->length + t0 + first + 1, count - first,
                          attention_mode, qk16_scores);
        if (rc) return rc;
#ifdef DECODER_BLOCK_T512_AV16_HMX
        if (qk16_scores) {
            rc = decoder_hmx_av16_prefix(b->hmx, t0, panel);
            if (rc) return rc;
            rc = attend_av16_finalize(b, qk16_scores, panel, t0);
            if (rc) return rc;
#ifdef DECODER_BLOCK_T512_AV16_TIMING
            const uint64_t *av16 = decoder_hmx_av16_ticks(b->hmx);
            b->ticks[DECODER_BLOCK_SEG_AV16_V_QUANT] = av16[DECODER_AV16_V_QUANT];
            b->ticks[DECODER_BLOCK_SEG_AV16_V_PACK] = av16[DECODER_AV16_V_PACK];
            b->ticks[DECODER_BLOCK_SEG_AV16_P_PACK] = av16[DECODER_AV16_P_PACK];
            b->ticks[DECODER_BLOCK_SEG_AV16_HMX] = av16[DECODER_AV16_HMX];
            b->ticks[DECODER_BLOCK_SEG_AV16_RESTORE] = av16[DECODER_AV16_RESTORE];
#endif
            LAP(b, DECODER_BLOCK_SEG_AV);
        }
#endif
        for (int i = first; i < count; ++i)
            if ((rc = block_quantize(b, b->pf_query[i], H, i))) return rc;
        LAP(b, DECODER_BLOCK_SEG_O_QUANT);
    }
#endif
    if ((rc = block_project(b, O, count, b->pf_residual[0], H, pack))) return rc;
    LAP(b, DECODER_BLOCK_SEG_O);
    // Gate likewise overwrites its scratch after all workers join.
    rc = block_prepare(b, count, x, b->norm2, b->pf_residual[0], b->pf_z[0], F, parallel_prep);
    if (rc) return rc;
    LAP(b, DECODER_BLOCK_SEG_FFN_PREP);
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
    if (t512 && count == DECODER_HMX_ROWS) {
        rc = ffn_tile_fuse(b, count, projection_options);
        if (rc) return rc;
    } else
#endif
    {
        if ((rc = block_project(b, GATE, count, b->pf_z[0], F, pack)) ||
            (rc = block_project(b, UP, count, b->pf_u[0], F, projection_options))) return rc;
        LAP(b, DECODER_BLOCK_SEG_GATE_UP);
#ifdef DECODER_BLOCK_FF
        if (FF_PARTS(b) > 1) {
#ifdef DECODER_BLOCK_PROFILE
            uint64_t calls[DECODER_BLOCK_MT_MAX * DECODER_BLOCK_EXP_KINDS] = {0};
            uint64_t skippable[DECODER_BLOCK_MT_MAX * DECODER_BLOCK_EXP_KINDS] = {0};
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
            memcpy(b->ff_shadow_z, b->pf_z, (size_t)count * sizeof(b->pf_z[0]));
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
            uint64_t swiglu_ticks[DECODER_BLOCK_MT_MAX][SWIGLU_TICK_COUNT] = {0};
#endif
            const struct decoder_block_ff ff = {DECODER_BLOCK_FF_TOKENS, count, b->pf_z[0], b->pf_u[0],
                                                b->pf_aq, b->pf_scale, b->ff_bits
#ifdef DECODER_BLOCK_SWIGLU_HVX_ENABLED
                                                , t512 || SWIGLU_MODE(b) != DECODER_BLOCK_SWIGLU_RECIP
                                                      ? SWIGLU_MODE(b) : DECODER_BLOCK_SWIGLU_EXP,
                                                b->swiglu_scratch[0]
#endif
#ifdef DECODER_BLOCK_PROFILE
                                                , calls, skippable
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
                                                , swiglu_ticks
#endif
            };
            ff_dispatch(b, &ff);
#ifdef DECODER_BLOCK_PROFILE
            for (int i = 0; i < FF_PARTS(b); ++i)
                for (int k = 0; k < DECODER_BLOCK_EXP_KINDS; ++k) {
                    b->exp_calls[k] += calls[i * DECODER_BLOCK_EXP_KINDS + k];
                    b->exp_skippable[k] += skippable[i * DECODER_BLOCK_EXP_KINDS + k];
                }
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
            for (int i = 0; i < FF_PARTS(b); ++i) {
                b->ticks[DECODER_BLOCK_SEG_SWIGLU_EXP_WORKERS] += swiglu_ticks[i][SWIGLU_EXP_TICKS];
                b->ticks[DECODER_BLOCK_SEG_SWIGLU_FINISH_WORKERS] += swiglu_ticks[i][SWIGLU_FINISH_TICKS];
                b->ticks[DECODER_BLOCK_SEG_SWIGLU_QUANT_WORKERS] += swiglu_ticks[i][SWIGLU_QUANT_TICKS];
            }
#endif
            for (int i = 0; i < count; ++i)
                if (b->ff_bits[i] == UINT32_MAX) return DECODER_BLOCK_BLOCK_NUMERIC;
#ifdef DECODER_BLOCK_FF_AUDIT
            for (int i = 0; i < count; ++i)
                ff_audit(b, b->ff_shadow_z[i], b->pf_u[i], b->pf_z[i],
                         b->pf_aq + (size_t)i * F, b->pf_scale[i]);
#endif
            LAP(b, DECODER_BLOCK_SEG_SWIGLU);
        } else
#endif
        for (int i = 0; i < count; ++i) {
            float *z = b->pf_z[i];
            const float *u = b->pf_u[i];
            for (int n = 0; n < F; ++n) {
#ifdef DECODER_BLOCK_PROFILE
                DECODER_BLOCK_EXP_COUNT(b->exp_calls, b->exp_skippable, DECODER_BLOCK_EXP_SWIGLU, -z[n]);
#endif
                z[n] = z[n] / (1.0f + expf(-z[n])) * u[n];
            }
            LAP(b, DECODER_BLOCK_SEG_SWIGLU);
            if ((rc = block_quantize(b, z, F, i))) return rc;
            LAP(b, DECODER_BLOCK_SEG_DOWN_QUANT);
        }
    }
    if ((rc = block_project(b, DOWN, count, b->next_y[t0], H, pack))) return rc;
    LAP(b, DECODER_BLOCK_SEG_DOWN);
    for (int i = 0; i < count; ++i) {
        float *y = b->next_y[t0 + i];
        int bad = 0;
#ifdef DECODER_BLOCK_RES_EXACT
        const int status = decoder_residual_add_hvx(y, b->pf_residual[i], H);
        if (status >= 0) bad = status;
        else
#endif
        for (int n = 0; n < H; ++n) {
            y[n] += b->pf_residual[i][n];
            if (!isfinite(y[n])) { bad = 1; break; }
        }
        if (bad) return DECODER_BLOCK_BLOCK_NUMERIC;
    }
    LAP(b, DECODER_BLOCK_SEG_DOWN_RESIDUAL);
    return DECODER_BLOCK_OK;
}
#endif

static int run_call(struct decoder_block *b, unsigned expected, unsigned rows, const float *input, float *out) {
    if (!rows || rows > DECODER_BLOCK_BATCH || expected != b->length || rows > DECODER_BLOCK_CAPACITY - expected)
        return DECODER_BLOCK_ARGUMENT;
#ifdef DECODER_BLOCK_PROFILE
    memset(b->ticks, 0, sizeof(b->ticks));
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
    memset(b->av16_detail, 0, sizeof(b->av16_detail));
#endif
#ifdef DECODER_BLOCK_T512_AV16_TIMING
    decoder_hmx_av16_reset_ticks(b->hmx);
#endif
    memset(b->exp_calls, 0, sizeof(b->exp_calls));
    memset(b->exp_skippable, 0, sizeof(b->exp_skippable));
#ifdef DECODER_BLOCK_T512_PROFILE_AB
    b->attn_jobs = b->attn_wait_ticks = 0;
#endif
#ifdef DECODER_BLOCK_T512_PROJ_AB
    b->proj_packs = b->proj_narrow = 0;
#endif
    b->mark = HAP_perf_get_qtimer_count();
#endif
#ifdef DECODER_BLOCK_ATTN_AUDIT
    memset(b->audit, 0, sizeof(b->audit));
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
    memset(b->ff_counters, 0, sizeof(b->ff_counters));
#endif
#ifdef DECODER_BLOCK_T512_PREP_WORKERS
    if (!expected && rows == DECODER_BLOCK_BATCH
#ifdef DECODER_BLOCK_T512_PROJ_AB
        && b->t512_proj_mode == DECODER_BLOCK_T512_PROJ_INPUT
#endif
    ) {
        if (!decoder_block_input_finite_hvx(input, (size_t)rows * H)) return DECODER_BLOCK_NONFINITE;
    } else
#endif
    {
        for (unsigned i = 0; i < rows * H; ++i)
            if (!isfinite(input[i])) return DECODER_BLOCK_NONFINITE;
    }
#ifdef DECODER_BLOCK_T512_PROJ_AB
    LAP(b, DECODER_BLOCK_SEG_INPUT_CHECK);
#endif
#ifdef DECODER_BLOCK_PFB
    if (rows > 1 && PF_BLOCK(b) > 1) {
        int attention_mode = 0;
#ifdef DECODER_BLOCK_T512_ATTN_AB
        if (!expected && rows == DECODER_BLOCK_BATCH) attention_mode = b->t512_attn_mode;
#elif defined(DECODER_BLOCK_T512_ATTN_BATCH)
        if (!expected && rows == DECODER_BLOCK_BATCH) attention_mode = DECODER_BLOCK_T512_ATTN_BATCH;
#endif
        unsigned block = PF_BLOCK(b), projection_options = 0;
        int parallel_prep = 0;
#ifdef DECODER_BLOCK_T512_PROJ_AB
        if (!expected && rows == DECODER_BLOCK_BATCH) {
            if (b->t512_proj_mode >= DECODER_BLOCK_T512_PROJ_64) block = 64;
            if (b->t512_proj_mode >= DECODER_BLOCK_T512_PROJ_REUSE) projection_options |= DECODER_HMX_REUSE_PACK;
            if (b->t512_proj_mode >= DECODER_BLOCK_T512_PROJ_NARROW) projection_options |= DECODER_HMX_NARROW;
            parallel_prep = b->t512_proj_mode >= DECODER_BLOCK_T512_PROJ_PREP;
        }
#else
#ifdef DECODER_BLOCK_T512_PREFILL_64
        if (!expected && rows == DECODER_BLOCK_BATCH) block = 64;
#endif
#ifdef DECODER_BLOCK_T512_PROJ_OPT
        if (!expected && rows == DECODER_BLOCK_BATCH)
            projection_options = DECODER_HMX_REUSE_PACK |
                (DECODER_BLOCK_T512_PROJ_OPT == 2 ? DECODER_HMX_NARROW : 0);
#endif
#ifdef DECODER_BLOCK_T512_PREP
        parallel_prep = !expected && rows == DECODER_BLOCK_BATCH;
#endif
#endif
        for (unsigned t = 0; t < rows; t += block) {
            const unsigned left = rows - t;
            const int rc = block_rows(b, t, left < block ? left : block, input + t * H,
                                      attention_mode, projection_options, parallel_prep,
                                      !expected && rows == DECODER_BLOCK_BATCH);
            if (rc) return rc;
        }
    } else
#endif
    for (unsigned t = 0; t < rows; ++t) {
        const int rc = row(b, t, input + t * H);
        if (rc) return rc;
    }
    memcpy(b->key + expected, b->next_key, rows * sizeof(b->next_key[0]));
    memcpy(b->value + expected, b->next_value, rows * sizeof(b->next_value[0]));
    memcpy(out, b->next_y, rows * sizeof(b->next_y[0]));
    b->length += rows;
    LAP(b, DECODER_BLOCK_SEG_COMMIT);
    return DECODER_BLOCK_OK;
}

int decoder_block_run(struct decoder_block *b, unsigned expected, unsigned rows, const float *input, float *out) {
#ifdef DECODER_BLOCK_HMX
    if (decoder_hmx_lock(b->hmx)) return DECODER_BLOCK_RESOURCE;
    const int rc = run_call(b, expected, rows, input, out);
    decoder_hmx_unlock(b->hmx);
    return rc;
#else
    return run_call(b, expected, rows, input, out);
#endif
}
