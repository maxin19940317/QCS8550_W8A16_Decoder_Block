// Quantized decoder block implementation using HMX projection sums and HVX attention by default.
// Attention QK/AV build switches are described below.
#include "decoder_block.h"
#include "linear_hvx.h"
#include "kernels.h"
#ifdef DECODER_BLOCK_HMX
#include "linear_hmx.h"
#endif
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
    float pf_query[DECODER_BLOCK_PF_MAX][H], pf_residual[DECODER_BLOCK_PF_MAX][H], pf_scale[DECODER_BLOCK_PF_MAX];
    int16_t pf_aq[DECODER_BLOCK_PF_MAX * F] __attribute__((aligned(128)));
#endif
#ifdef DECODER_BLOCK_MT_AB
    int gate_up_parts, down_parts;
#endif
#ifdef DECODER_BLOCK_PROFILE
    uint64_t mark, ticks[DECODER_BLOCK_SEGMENTS];
#endif
#ifdef DECODER_BLOCK_HMX
    struct decoder_hmx *hmx;
#endif
};
#ifdef DECODER_BLOCK_PROFILE
const uint64_t *decoder_block_ticks(const struct decoder_block *block) { return block->ticks; }
#endif
#ifdef DECODER_BLOCK_ATTN_AB
void decoder_block_set_attn(struct decoder_block *block, int mode) { block->attn_mode = mode; }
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
    decoder_quantize_values(x, bits, width, b->aq, scale);
    return DECODER_BLOCK_OK;
}

#ifdef DECODER_BLOCK_HMX
// Calls with fewer output values than this keep the tail on the calling thread.
enum { HMX_TAIL_PARALLEL_VALUES = 4096 };

static int hmx_project(struct decoder_block *b, int op, const int16_t *aq, int tokens, const float *a_scales,
                       float *y, int stride) {
    const int count = outputs[op];
    const int64_t *sum = decoder_hmx_dot(b->hmx, op, aq, tokens);
    if (!sum) return DECODER_BLOCK_RESOURCE;
    int nonfinite[DECODER_BLOCK_MT_MAX] = {0};
    const struct decoder_block_tail tail = {sum, b->scale[op], a_scales, y, tokens, count, stride, nonfinite};
    struct decoder_block_job job = {.parts = 1, .tail = &tail};
#ifdef DECODER_BLOCK_MT
    if (tokens * count >= HMX_TAIL_PARALLEL_VALUES) job.parts = GATE_UP_PARTS(b);
    if (job.parts > 1)
        decoder_block_pool_run(&b->pool, &job, b->low, b->high);
    else
#endif
        decoder_block_part_run(&job, 0, b->low, b->high);
    for (int i = 0; i < DECODER_BLOCK_MT_MAX; ++i)
        if (nonfinite[i]) return DECODER_BLOCK_LINEAR_NUMERIC;
    return DECODER_BLOCK_OK;
}
#endif

static int project(struct decoder_block *b, int op, float scale, float *y) {
    const int width = widths[op], count = outputs[op];
#ifdef DECODER_BLOCK_HMX
    (void)width;
    return hmx_project(b, op, b->aq, 1, &scale, y, count);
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
    decoder_quantize_values(gate, bits, F, b->ff_shadow_aq, &want);
    if (memcmp(gate, z, F * sizeof(float)) || memcmp(b->ff_shadow_aq, aq, F * sizeof(int16_t)) ||
        memcmp(&want, &scale, sizeof(float)))
        ++b->ff_counters[DECODER_BLOCK_FF_MISMATCH];
    if (want == 0.0f) ++b->ff_counters[DECODER_BLOCK_FF_ZERO_SCALE];
    else if (want < 1.17549435e-38f) ++b->ff_counters[DECODER_BLOCK_FF_SUBNORMAL_SCALE];
}
#endif

static void norm(const float *input, const float *weight, float *out) {
    double ss = 0;
    for (int i = 0; i < H; ++i) ss += (double)input[i] * input[i];
    float inv = 1.0f / sqrtf((float)(ss / H) + 1e-6f);
    for (int i = 0; i < H; ++i) out[i] = input[i] * inv * weight[i];
}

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

static int attend(struct decoder_block *b, unsigned last) {
#if DECODER_BLOCK_ATTN_WORKERS > 1
    if (last + 1 >= DECODER_BLOCK_ATTN_PARALLEL_ROWS) {
        const struct decoder_block_attn split = {b->query, b->key[0], b->next_key[0], b->value[0], b->next_value[0],
            b->length, last + 1, ATTN_MODE(b) == DECODER_BLOCK_ATTN_VECTOR_PREFETCH, b->split_score[0], b->att,
            b->split_status};
        const struct decoder_block_job job = {.parts = DECODER_BLOCK_ATTN_WORKERS, .attn = &split};
        decoder_block_pool_run(&b->pool, &job, b->low, b->high);
        LAP(b, DECODER_BLOCK_SEG_QK);
        for (int i = 0; i < DECODER_BLOCK_ATTN_WORKERS; ++i)
            if (b->split_status[i]) return b->split_status[i];
        return DECODER_BLOCK_OK;
    }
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
    norm(x, b->norm1, b->x);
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
    if ((rc = quantize(b, b->x, H, &scale)) ||
        (rc = project(b, O, scale, b->residual))) return rc;
    for (int i = 0; i < H; ++i) b->residual[i] += x[i];
    LAP(b, DECODER_BLOCK_SEG_O);
    norm(b->residual, b->norm2, b->x);
    if ((rc = quantize(b, b->x, H, &scale))) return rc;
    LAP(b, DECODER_BLOCK_SEG_FFN_PREP);
    if ((rc = project(b, GATE, scale, b->z)) ||
        (rc = project(b, UP, scale, b->u))) return rc;
    LAP(b, DECODER_BLOCK_SEG_GATE_UP);
#if defined(DECODER_BLOCK_FF) && defined(DECODER_BLOCK_FFN_DECODE)
    if (FF_PARTS(b) > 1) {
#ifdef DECODER_BLOCK_FF_AUDIT
        memcpy(b->ff_shadow_z[0], b->z, sizeof(b->z));
#endif
        struct decoder_block_ff ff = {DECODER_BLOCK_FF_SWIGLU, 1, b->z, b->u, b->aq, b->ff_scale, b->ff_bits};
        ff_dispatch(b, &ff);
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
        for (int i = 0; i < F; ++i) b->z[i] = b->z[i] / (1.0f + expf(-b->z[i])) * b->u[i];
        LAP(b, DECODER_BLOCK_SEG_SWIGLU);
        if ((rc = quantize(b, b->z, F, &scale))) return rc;
        LAP(b, DECODER_BLOCK_SEG_DOWN_QUANT);
    }
    if ((rc = project(b, DOWN, scale, y))) return rc;
    for (int i = 0; i < H; ++i) {
        y[i] += b->residual[i];
        if (!isfinite(y[i])) return DECODER_BLOCK_BLOCK_NUMERIC;
    }
    LAP(b, DECODER_BLOCK_SEG_DOWN);
    return DECODER_BLOCK_OK;
}

#ifdef DECODER_BLOCK_PFB
// Quantizes `x` into token `i` of the block activation buffer.
static int block_quantize(struct decoder_block *b, const float *x, int width, int i) {
    const uint32_t bits = decoder_quant_amax(x, width);
    if (bits == UINT32_MAX) return DECODER_BLOCK_BLOCK_NUMERIC;
    decoder_quantize_values(x, bits, width, b->pf_aq + (size_t)i * width, &b->pf_scale[i]);
    return DECODER_BLOCK_OK;
}

static int block_project(struct decoder_block *b, int op, int tokens, float *y, int stride) {
#ifdef DECODER_BLOCK_HMX
    return hmx_project(b, op, b->pf_aq, tokens, b->pf_scale, y, stride);
#else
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

// Rows t0 .. t0 + count of the current call. Every token goes through the same operations as row().
static int block_rows(struct decoder_block *b, unsigned t0, int count, const float *x) {
    int rc;
    for (int i = 0; i < count; ++i) {
        norm(x + (size_t)i * H, b->norm1, b->x);
        if ((rc = block_quantize(b, b->x, H, i))) return rc;
    }
    LAP(b, DECODER_BLOCK_SEG_QKV_PREP);
    if ((rc = block_project(b, Q, count, b->pf_query[0], H)) ||
        (rc = block_project(b, K, count, b->next_key[t0], V)) ||
        (rc = block_project(b, V_PROJ, count, b->next_value[t0], V))) return rc;
    LAP(b, DECODER_BLOCK_SEG_QKV_LINEAR);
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
    for (int i = 0; i < count; ++i) {
        // Attention for a token reads KV rows up to its own position only.
        memcpy(b->query, b->pf_query[i], sizeof(b->query));
        if ((rc = attend(b, b->length + t0 + i))) return rc;
        memcpy(b->x, b->att, sizeof(b->x));
        if ((rc = block_quantize(b, b->x, H, i))) return rc;
        LAP(b, DECODER_BLOCK_SEG_O);
    }
    if ((rc = block_project(b, O, count, b->pf_residual[0], H))) return rc;
    LAP(b, DECODER_BLOCK_SEG_O);
    for (int i = 0; i < count; ++i) {
        for (int n = 0; n < H; ++n) b->pf_residual[i][n] += x[(size_t)i * H + n];
        norm(b->pf_residual[i], b->norm2, b->x);
        if ((rc = block_quantize(b, b->x, H, i))) return rc;
    }
    LAP(b, DECODER_BLOCK_SEG_FFN_PREP);
    if ((rc = block_project(b, GATE, count, b->pf_z[0], F)) ||
        (rc = block_project(b, UP, count, b->pf_u[0], F))) return rc;
    LAP(b, DECODER_BLOCK_SEG_GATE_UP);
#ifdef DECODER_BLOCK_FF
    if (FF_PARTS(b) > 1) {
#ifdef DECODER_BLOCK_FF_AUDIT
        memcpy(b->ff_shadow_z, b->pf_z, (size_t)count * sizeof(b->pf_z[0]));
#endif
        const struct decoder_block_ff ff = {DECODER_BLOCK_FF_TOKENS, count, b->pf_z[0], b->pf_u[0], b->pf_aq, b->pf_scale,
                                 b->ff_bits};
        ff_dispatch(b, &ff);
        for (int i = 0; i < count; ++i)
            if (b->ff_bits[i] == UINT32_MAX) return DECODER_BLOCK_BLOCK_NUMERIC;
#ifdef DECODER_BLOCK_FF_AUDIT
        for (int i = 0; i < count; ++i)
            ff_audit(b, b->ff_shadow_z[i], b->pf_u[i], b->pf_z[i], b->pf_aq + (size_t)i * F, b->pf_scale[i]);
#endif
        LAP(b, DECODER_BLOCK_SEG_SWIGLU);
    } else
#endif
    for (int i = 0; i < count; ++i) {
        float *z = b->pf_z[i];
        const float *u = b->pf_u[i];
        for (int n = 0; n < F; ++n) z[n] = z[n] / (1.0f + expf(-z[n])) * u[n];
        LAP(b, DECODER_BLOCK_SEG_SWIGLU);
        if ((rc = block_quantize(b, z, F, i))) return rc;
        LAP(b, DECODER_BLOCK_SEG_DOWN_QUANT);
    }
    if ((rc = block_project(b, DOWN, count, b->next_y[t0], H))) return rc;
    for (int i = 0; i < count; ++i) {
        float *y = b->next_y[t0 + i];
        for (int n = 0; n < H; ++n) {
            y[n] += b->pf_residual[i][n];
            if (!isfinite(y[n])) return DECODER_BLOCK_BLOCK_NUMERIC;
        }
    }
    LAP(b, DECODER_BLOCK_SEG_DOWN);
    return DECODER_BLOCK_OK;
}
#endif

static int run_call(struct decoder_block *b, unsigned expected, unsigned rows, const float *input, float *out) {
    if (!rows || rows > DECODER_BLOCK_BATCH || expected != b->length || rows > DECODER_BLOCK_CAPACITY - expected)
        return DECODER_BLOCK_ARGUMENT;
#ifdef DECODER_BLOCK_PROFILE
    memset(b->ticks, 0, sizeof(b->ticks));
    b->mark = HAP_perf_get_qtimer_count();
#endif
#ifdef DECODER_BLOCK_ATTN_AUDIT
    memset(b->audit, 0, sizeof(b->audit));
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
    memset(b->ff_counters, 0, sizeof(b->ff_counters));
#endif
    for (unsigned i = 0; i < rows * H; ++i)
        if (!isfinite(input[i])) return DECODER_BLOCK_NONFINITE;
#ifdef DECODER_BLOCK_PFB
    if (rows > 1 && PF_BLOCK(b) > 1) {
        for (unsigned t = 0; t < rows; t += PF_BLOCK(b)) {
            const unsigned left = rows - t, block = PF_BLOCK(b);
            const int rc = block_rows(b, t, left < block ? left : block, input + t * H);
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
