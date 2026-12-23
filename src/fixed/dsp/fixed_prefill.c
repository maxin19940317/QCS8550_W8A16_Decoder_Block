#include "fixed_prefill.h"

#include "decoder_block.h"
#include "fixed_kernels.h"
#include "fixed_prefill_kernels.h"
#include "fixed_prefill_softmax.h"
#include "fixed_profile.h"

#if defined(DECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE) && defined(DECODER_BLOCK_FIXED_T512_RMS_HVX_SUM)
#error "RMS exact-root-once is mutually exclusive with HVX integer sum"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE) && \
    (!defined(DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK) || !defined(DECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK))
#error "RMS exact-root-once requires split and mask fallback"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK) && \
    (!defined(DECODER_BLOCK_FIXED_T512_RMS_OPT) || !defined(DECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD) || \
     (!defined(DECODER_BLOCK_FIXED_T512_RMS_HVX_SUM) && !defined(DECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE)) || \
     !defined(DECODER_BLOCK_FIXED_T512_RMS_HVX))
#error "RMS split fallback requires the validated OPT/HVX/dynamic-guard path with SUM or EXACT_ROOT_ONCE"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK) && !defined(DECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK)
#error "RMS mask fallback requires split fallback"
#endif
#if 0 && (!defined(DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK) || !defined(DECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK) || !defined(DECODER_BLOCK_FIXED_T512_RMS_HVX_SUM))
#error "RMS fallback opt requires RMS_HVX_SUM, RMS_SPLIT_FALLBACK and RMS_MASK_FALLBACK"
#endif

#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX)
#include "fixed_prefill_soa.h"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_RMS_HVX) && defined(__HVX__)
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

#ifndef __hexagon__
#include <malloc.h>
#endif
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { ALIGN = 128, ROWS = DECODER_BLOCK_BATCH, TILE = FIXED_PREFILL_ROWS,
       HIDDEN = DECODER_BLOCK_HIDDEN, KV = DECODER_BLOCK_KV, FFN = DECODER_BLOCK_FFN,
       HEADS = HIDDEN / DECODER_BLOCK_HEAD, SCORE = HEADS * TILE * ROWS,
       FFN_ROWS = FIXED_PREFILL_FFN_ROWS };
#ifdef DECODER_BLOCK_FIXED_T512_MEMORY_TRACE
struct decoder_fixed_memory_trace fixed_memory_trace;
unsigned fixed_memory_tile;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_CACHED
enum { PROJECT_CHANNELS = 3 * HIDDEN + 2 * KV + 2 * FFN };
#endif
enum fixed_prefill_lifecycle {
    FIXED_PREFILL_BUILDING = 1,
    FIXED_PREFILL_READY = 2,
    FIXED_PREFILL_CLEANUP_PENDING = 3,
};

struct fixed_prefill {
    struct fixed_prefill_config c;
    struct fixed_prefill_hmx *hmx;
    struct fixed_projector *projector;
    enum fixed_prefill_lifecycle lifecycle;
    uint16_t *all_hidden, *all_key, *all_value;
    uint8_t *key8, *value8;
    int32_t *key_sum;
    uint16_t *hidden, *rms, *q, *k, *v, *qk, *score, *probability, *av, *o, *residual;
    uint16_t *gate, *up, *product, *silu, *exp;
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
    uint32_t probability_sums[HEADS * TILE];
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SCORE_LUT
    uint16_t *score_table;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_MAP
    uint16_t *rope_map;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_HVX
    float *rms_params;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_CACHED
    struct fixed_prefill_project_channel *project_channels;
    struct fixed_prefill_project_channel *project_op[FIXED_PREFILL_OPS];
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX)
    int32_t *project_soa_memory;
    struct project_soa project_soa[FIXED_PREFILL_OPS];
#endif
#if !defined(DECODER_BLOCK_FIXED_T512_PROJ_DIRECT) && !defined(DECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE)
    uint16_t *project_stage;
#endif
#endif
    size_t exp_entries;
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    uint16_t *dump;
    int dump_ready;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
    struct proj_pipeline_ctx proj_pipe;
#endif
};

static int multiply_size(size_t a, size_t b, size_t *out) {
    if (!out || (a && b > SIZE_MAX / a)) return -1;
    *out = a * b;
    return 0;
}

static int valid_encoding(struct fixed_encoding e) {
    return isfinite(e.scale) && e.scale > 0 && e.offset <= 0;
}

#ifdef FIXED_PREFILL_TEST_HOOKS
static int fail_step, create_step, live, reverse_ok = 1, fail_tile = -1, fail_stage = -1;
static void *allocations[FIXED_PREFILL_CREATE_STEPS];
static uint8_t trace_tile[8 * FIXED_PREFILL_STAGE_COUNT], trace_stage[8 * FIXED_PREFILL_STAGE_COUNT];
static size_t trace_count;

void fixed_prefill_test_reset(void) {
    fail_step = 0; create_step = 0; fail_tile = -1; fail_stage = -1; trace_count = 0;
    if (live) reverse_ok = 0; else reverse_ok = 1;
}
void fixed_prefill_fail_allocation_at(int step) { fail_step = step; }
int fixed_prefill_live_allocations(void) { return live; }
int fixed_prefill_reverse_cleanup_ok(void) { return reverse_ok; }
void fixed_prefill_test_fail_stage(int tile, int stage) { fail_tile = tile; fail_stage = stage; }
size_t fixed_prefill_test_trace_count(void) { return trace_count; }
int fixed_prefill_test_trace_tile(size_t i) { return i < trace_count ? trace_tile[i] : -1; }
int fixed_prefill_test_trace_stage(size_t i) { return i < trace_count ? trace_stage[i] : -1; }

static int create_gate(void) { return ++create_step == fail_step ? -1 : 0; }
static void remember(void *p) {
    if (!p) return;
    if (live >= FIXED_PREFILL_CREATE_STEPS) reverse_ok = 0;
    else allocations[live++] = p;
}
static void forget(void *p) {
    if (!p) return;
    if (!live || allocations[live - 1] != p) reverse_ok = 0;
    else --live;
}
static int stage_gate(int tile, int stage) {
    if (trace_count < sizeof trace_tile) {
        trace_tile[trace_count] = (uint8_t)tile;
        trace_stage[trace_count++] = (uint8_t)stage;
    }
    return tile == fail_tile && stage == fail_stage ? DECODER_BLOCK_RESOURCE : DECODER_BLOCK_OK;
}
#else
static int create_gate(void) { return 0; }
static void remember(void *p) { (void)p; }
static void forget(void *p) { (void)p; }
static int stage_gate(int tile, int stage) { (void)tile; (void)stage; return DECODER_BLOCK_OK; }
#endif

static void *allocate_aligned(size_t count, size_t item) {
    size_t bytes;
    if (create_gate() || multiply_size(count, item, &bytes) || !bytes || bytes > SIZE_MAX - (ALIGN - 1)) return NULL;
    void *p = memalign(ALIGN, bytes);
    if (p) remember(p);
    return p;
}

static void release(void *p) { forget(p); free(p); }

static int validate_config(const struct fixed_prefill_config *c) {
    if (!c || !c->weights || !c->gamma1 || !c->gamma2 || !c->bias1 || !c->bias2 || !c->rope_sign ||
        !c->q_bias || !c->k_bias || !c->v_bias || !c->cos || !c->sin || !(c->epsilon > 0) || !isfinite(c->epsilon) ||
        !valid_encoding(c->q_bias_encoding) || !valid_encoding(c->k_bias_encoding) ||
        !valid_encoding(c->v_bias_encoding) || !valid_encoding(c->k8) || !valid_encoding(c->v8)) return 0;
    static const size_t widths[FIXED_PREFILL_OPS] = {HIDDEN, HIDDEN, HIDDEN, HIDDEN, HIDDEN, HIDDEN, FFN};
    static const size_t outputs[FIXED_PREFILL_OPS] = {HIDDEN, KV, KV, HIDDEN, FFN, FFN, HIDDEN};
    for (int i = 0; i < FIXED_PREFILL_TENSOR_COUNT; ++i) if (!valid_encoding(c->tensor[i])) return 0;
    for (size_t i = 0; i < HIDDEN; ++i)
        if (!isfinite(c->gamma1[i]) || !isfinite(c->gamma2[i]) ||
            !isfinite(c->bias1[i]) || !isfinite(c->bias2[i])) return 0;
    for (int i = 0; i < FIXED_PREFILL_OPS; ++i)
        if (!c->weights[i].codes || !c->weights[i].scales || !c->weights[i].row_sums ||
            c->weights[i].width != widths[i] || c->weights[i].rows != outputs[i]) return 0;
    return 1;
}

int fixed_prefill_busy(const struct fixed_prefill *p) {
#ifndef FIXED_PREFILL_FAKE_PIPELINE
    return p && (fixed_projector_busy(p->projector) ||
                 (p->hmx && fixed_prefill_hmx_prepare_destroy(p->hmx) != 0));
#else
    (void)p;
    return 0;
#endif
}

int fixed_prefill_faulted(const struct fixed_prefill *p) {
    if (!p) return 0;
    if (p->lifecycle == FIXED_PREFILL_CLEANUP_PENDING) return 1;
#ifndef FIXED_PREFILL_FAKE_PIPELINE
    return p->hmx && fixed_prefill_hmx_faulted(p->hmx);
#else
    return 0;
#endif
}

int fixed_prefill_cleanup_pending(const struct fixed_prefill *p) {
    return p && p->lifecycle == FIXED_PREFILL_CLEANUP_PENDING;
}

size_t fixed_prefill_vtcm_bytes(const struct fixed_prefill *p) {
#ifndef FIXED_PREFILL_FAKE_PIPELINE
    return p && p->hmx ? fixed_prefill_hmx_vtcm_bytes(p->hmx) : 0;
#else
    (void)p;
    return 0;
#endif
}

int fixed_prefill_destroy(struct fixed_prefill *p) {
    if (!p) return 0;
    p->lifecycle = FIXED_PREFILL_CLEANUP_PENDING;
#ifndef FIXED_PREFILL_FAKE_PIPELINE
    if (p->projector && fixed_projector_busy(p->projector)) return -1;
    if (p->hmx && fixed_prefill_hmx_prepare_destroy(p->hmx)) return -1;
    if (p->projector) {
        if (fixed_projector_destroy(p->projector)) return -1;
        p->projector = NULL;
    }
    if (p->hmx) {
        if (fixed_prefill_hmx_destroy(p->hmx)) return -1;
        p->hmx = NULL;
    }
#endif
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    release(p->dump);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_CACHED
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX)
    release(p->project_soa_memory);
#endif
#if !defined(DECODER_BLOCK_FIXED_T512_PROJ_DIRECT) && !defined(DECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE)
    release(p->project_stage);
#endif
    release(p->project_channels);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_HVX
    release(p->rms_params);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_MAP
    release(p->rope_map);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SCORE_LUT
    release(p->score_table);
#endif
    release(p->exp); release(p->silu); release(p->product); release(p->up); release(p->gate);
    release(p->residual); release(p->o); release(p->av); release(p->probability); release(p->score); release(p->qk);
    release(p->v); release(p->k); release(p->q); release(p->rms); release(p->hidden);
    release(p->key_sum); release(p->value8); release(p->key8);
    release(p->all_value); release(p->all_key); release(p->all_hidden);
    release(p);
    return 0;
}

int fixed_prefill_create(const struct fixed_prefill_config *c, struct fixed_prefill **out) {
    if (!out) return DECODER_BLOCK_ARGUMENT;
    *out = NULL;
    if (!validate_config(c)) return DECODER_BLOCK_FORMAT;
    struct fixed_prefill *p = allocate_aligned(1, sizeof(*p));
    if (!p) return DECODER_BLOCK_RESOURCE;
    memset(p, 0, sizeof(*p)); p->c = *c; p->lifecycle = FIXED_PREFILL_BUILDING;
#define ALLOC(field, count) do { p->field = allocate_aligned((count), sizeof(*p->field)); if (!p->field) goto resource; } while (0)
    ALLOC(all_hidden, (size_t)ROWS * HIDDEN); ALLOC(all_key, (size_t)ROWS * KV); ALLOC(all_value, (size_t)ROWS * KV);
    ALLOC(key8, (size_t)ROWS * KV); ALLOC(value8, (size_t)ROWS * KV); ALLOC(key_sum, (size_t)ROWS * 2);
    ALLOC(hidden, (size_t)TILE * HIDDEN); ALLOC(rms, (size_t)(FFN_ROWS + (FFN_ROWS > TILE ? TILE : 0)) * HIDDEN); ALLOC(q, (size_t)TILE * HIDDEN);
    ALLOC(k, (size_t)TILE * KV); ALLOC(v, (size_t)TILE * KV); ALLOC(qk, SCORE); ALLOC(score, SCORE);
    ALLOC(probability, SCORE); ALLOC(av, (size_t)TILE * HIDDEN); ALLOC(o, (size_t)FFN_ROWS * HIDDEN);
    ALLOC(residual, (size_t)FFN_ROWS * HIDDEN); ALLOC(gate, (size_t)FFN_ROWS * FFN); ALLOC(up, (size_t)FFN_ROWS * FFN);
    ALLOC(product, (size_t)FFN_ROWS * FFN); ALLOC(silu, 65536); ALLOC(exp, 65536);
#ifdef DECODER_BLOCK_FIXED_T512_SCORE_LUT
    ALLOC(score_table, 65536);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_MAP
    ALLOC(rope_map, 4u * 65536u);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_HVX
    ALLOC(rms_params, 4u * HIDDEN);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_CACHED
    ALLOC(project_channels, PROJECT_CHANNELS);
#if !defined(DECODER_BLOCK_FIXED_T512_PROJ_DIRECT) && !defined(DECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE)
    ALLOC(project_stage, (size_t)FFN_ROWS * FFN);
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX)
    ALLOC(project_soa_memory, (size_t)PROJECT_CHANNELS * 5);
#endif
#endif
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    ALLOC(dump, FIXED_T512_DUMP_CODES);
#endif
#undef ALLOC
#ifndef FIXED_PREFILL_FAKE_PIPELINE
    if (create_gate()) goto resource;
    const int8_t *weights[FIXED_PREFILL_OPS];
    const int widths[FIXED_PREFILL_OPS] = {HIDDEN, HIDDEN, HIDDEN, HIDDEN, HIDDEN, HIDDEN, FFN};
    const int outputs[FIXED_PREFILL_OPS] = {HIDDEN, KV, KV, HIDDEN, FFN, FFN, HIDDEN};
    for (int i = 0; i < FIXED_PREFILL_OPS; ++i) weights[i] = c->weights[i].codes;
    if (fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &p->hmx) ||
        fixed_prefill_hmx_lock(p->hmx)) goto resource;
    if (create_gate() || fixed_projector_create(&p->projector)) goto resource;
#else
    if (create_gate() || create_gate()) goto resource;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_CACHED
    {
        const int in_tensor[FIXED_PREFILL_OPS] = {
            FIXED_PREFILL_RMS1, FIXED_PREFILL_RMS1, FIXED_PREFILL_RMS1, FIXED_PREFILL_O_IN_2D,
            FIXED_PREFILL_RMS2, FIXED_PREFILL_RMS2, FIXED_PREFILL_SILU_PRODUCT};
        const int out_tensor[FIXED_PREFILL_OPS] = {
            FIXED_PREFILL_Q_MATMUL_SPLIT, FIXED_PREFILL_K_MATMUL_SPLIT, FIXED_PREFILL_V_MATMUL_SPLIT,
            FIXED_PREFILL_O_CODE, FIXED_PREFILL_GATE_CODE, FIXED_PREFILL_UP_CODE, FIXED_PREFILL_DOWN_CODE};
        size_t offset = 0;
        for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
#ifdef FIXED_PREFILL_FAKE_PIPELINE
            const int32_t *sums = c->weights[op].row_sums;
#else
            const int32_t *sums = fixed_prefill_hmx_row_sums(p->hmx, op);
#endif
            p->project_op[op] = p->project_channels + offset;
            if (fixed_prefill_project_prepare(sums, c->weights[op].scales, c->weights[op].rows,
                                              c->tensor[in_tensor[op]], c->tensor[out_tensor[op]],
                                              p->project_op[op])) goto resource;
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX)
            if (project_soa_prepare(p->project_op[op], c->weights[op].rows,
                                    p->project_soa_memory + offset * 5,
                                    c->weights[op].rows * 5, &p->project_soa[op])) goto resource;
#endif
            offset += c->weights[op].rows;
        }
        if (offset != PROJECT_CHANNELS) goto resource;
    }
#endif
    if (fixed_prefill_silu_table(c->tensor[FIXED_PREFILL_GATE_CODE], c->tensor[FIXED_PREFILL_GATE_SIGMOID],
                                 c->tensor[FIXED_PREFILL_SILU], p->silu, 65536)) goto resource;
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT
    {
        uint16_t *vtcm_silu = fixed_prefill_hmx_swiglu_vtcm(p->hmx, NULL);
        if (!vtcm_silu) goto resource;
        memcpy(vtcm_silu, p->silu, (size_t)65536 * sizeof(*p->silu));
    }
#endif
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_MAP
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_HVX
    if (fixed_prefill_rope_map_signs(c->tensor[FIXED_PREFILL_Q_CODE], c->tensor[FIXED_PREFILL_Q_ROPE_SWAP],
                                     c->tensor[FIXED_PREFILL_Q_ROPE_SIGNED],
                                     c->rope_sign[0], c->rope_sign[32], p->rope_map) ||
        fixed_prefill_rope_map_signs(c->tensor[FIXED_PREFILL_K_CODE], c->tensor[FIXED_PREFILL_K_ROPE_SWAP],
                                     c->tensor[FIXED_PREFILL_K_ROPE_SIGNED],
                                     c->rope_sign[0], c->rope_sign[32], p->rope_map + 2u * 65536u)) goto resource;
#else
    if (fixed_prefill_rope_map(c->tensor[FIXED_PREFILL_Q_CODE], c->tensor[FIXED_PREFILL_Q_ROPE_SWAP],
                               c->tensor[FIXED_PREFILL_Q_ROPE_SIGNED], p->rope_map) ||
        fixed_prefill_rope_map(c->tensor[FIXED_PREFILL_K_CODE], c->tensor[FIXED_PREFILL_K_ROPE_SWAP],
                               c->tensor[FIXED_PREFILL_K_ROPE_SIGNED], p->rope_map + 2u * 65536u)) goto resource;
#endif
#endif
    p->exp_entries = fixed_prefill_exp_table(c->tensor[FIXED_PREFILL_MASKED_QK_NCF].scale, p->exp, 65536);
    if (!p->exp_entries) goto resource;
#ifdef DECODER_BLOCK_FIXED_T512_RMS_HVX
    {
        float *g1 = p->rms_params;
        float *b1 = g1 + HIDDEN;
        float *g2 = b1 + HIDDEN;
        float *b2 = g2 + HIDDEN;
        const struct fixed_encoding out1 = c->tensor[FIXED_PREFILL_RMS1];
        const struct fixed_encoding out2 = c->tensor[FIXED_PREFILL_RMS2];
        for (size_t i = 0; i < HIDDEN; ++i) {
            g1[i] = (float)c->gamma1[i];
            g2[i] = (float)c->gamma2[i];
#ifdef DECODER_BLOCK_FIXED_T512_RMS_CENTERED
            b1[i] = (float)(c->bias1[i] / out1.scale);
            b2[i] = (float)(c->bias2[i] / out2.scale);
#else
            b1[i] = (float)(c->bias1[i] / out1.scale - out1.offset);
            b2[i] = (float)(c->bias2[i] / out2.scale - out2.offset);
#endif
        }
    }
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SCORE_LUT
    const struct fixed_encoding *t = c->tensor;
    const struct fixed_prefill_qk_postprocess_contract post = {
        t[FIXED_PREFILL_QK], t[FIXED_PREFILL_ATTENTION_SCALE], t[FIXED_PREFILL_SCALED_QK],
        t[FIXED_PREFILL_SCALED_QK_NFC], t[FIXED_PREFILL_MASK], t[FIXED_PREFILL_MASK_NFC],
        t[FIXED_PREFILL_MASKED_QK], t[FIXED_PREFILL_MASKED_QK_NCF], c->attention_scale_code};
    if (fixed_prefill_qk_score_table(&post, p->score_table, 65536)) goto resource;
#endif
    p->lifecycle = FIXED_PREFILL_READY;
    *out = p;
    return DECODER_BLOCK_OK;
resource:
#ifndef FIXED_PREFILL_FAKE_PIPELINE
    if (!p->projector && p->hmx && fixed_prefill_hmx_cleanup_pending(p->hmx)) {
#ifndef FIXED_PREFILL_MUTATION_DROP_FAILED_CREATE_OWNER
        p->lifecycle = FIXED_PREFILL_CLEANUP_PENDING;
        *out = p;
#endif
        return DECODER_BLOCK_RESOURCE;
    }
#endif
    if (fixed_prefill_destroy(p)) {
#ifndef FIXED_PREFILL_MUTATION_DROP_FAILED_CREATE_OWNER
        p->lifecycle = FIXED_PREFILL_CLEANUP_PENDING;
        *out = p;
#endif
    }
    return DECODER_BLOCK_RESOURCE;
}

#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
struct requant_rows {
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    const int32_t *sum;
#else
    const int64_t *sum;
#endif
    const struct fixed_prefill_project_channel *channels;
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX)
    const struct project_soa *soa;
#endif
    struct fixed_encoding out;
    size_t width;
    uint16_t *scratch, *codes;
};

int fixed_prefill_requant_part(const void *context, size_t first, size_t rows) {
    const struct requant_rows *r = context;
    const size_t at = first * r->width;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_HVX
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE
    return project_soa_blocks_direct(r->sum + at, rows, r->width, r->out, r->channels, r->soa,
                                     r->codes + at);
#else
    return project_soa_blocks(r->sum + at, rows, r->width, r->out, r->channels, r->soa,
                              r->scratch + at, rows * r->width, r->codes + at);
#endif
#else
    return fixed_prefill_project_blocks_prepared(r->sum + at, rows, r->width, r->out, r->channels,
                                                r->scratch + at, rows * r->width, r->codes + at);
#endif
#else
    return fixed_prefill_project_prepared(r->sum + at, rows, r->width, r->out, r->channels,
                                          r->scratch + at, rows * r->width, r->codes + at);
#endif
}
#endif

#if defined(DECODER_BLOCK_FIXED_T512_RMS_HVX) && defined(__HVX__)
static int rms_float_bits(float value) {
    int bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}
static int rms_normal_params(const struct fixed_prefill_rms_work *r) {
    if (!(r->in.scale >= 0x1p-500 && r->in.scale <= 0x1p490)) return 0;
    /* Pre-operation domain, not a check of potentially saturated qf32 results.
     * See docs/fixed/evidence/r7-rms-domain-20261218.md. */
    if (!(r->out.scale >= 0x1p-128 && r->out.scale <= 0x1p128)) return 0;
    const double bias_min = r->out.scale * 0x1p-32;
    const double bias_max = r->out.scale * 0x1p32;
    for (size_t i = 0; i < HIDDEN; ++i) {
        if (!isfinite(r->gamma[i]) || !isfinite(r->bias[i]) ||
            !isfinite(r->gamma_f[i]) || !isfinite(r->bias_f[i]) ||
            (r->gamma[i] && (fabs(r->gamma[i]) < 0x1p-32 || fabs(r->gamma[i]) > 0x1p32)) ||
            (r->bias[i] && (fabs(r->bias[i]) < bias_min || fabs(r->bias[i]) > bias_max)) ||
            (r->gamma_f[i] && (fabsf(r->gamma_f[i]) < 0x1p-32f || fabsf(r->gamma_f[i]) > 0x1p32f)) ||
            (r->bias_f[i] && (fabsf(r->bias_f[i]) < 0x1p-32f || fabsf(r->bias_f[i]) > 0x1p33f))) return 0;
    }
    return 1;
}
#if defined(DECODER_BLOCK_FIXED_T512_RMS_OPT) && !defined(DECODER_BLOCK_FIXED_T512_RMS_NATIVE_QF32)
#ifdef DECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK
#ifdef DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK
static const uint32_t rms_lane_bits[32] __attribute__((aligned(128))) = {
    1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u,
    256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u, 32768u,
    65536u, 131072u, 262144u, 524288u, 1048576u, 2097152u, 4194304u, 8388608u,
    16777216u, 33554432u, 67108864u, 134217728u, 268435456u, 536870912u, 1073741824u, 2147483648u
};
#endif
static inline uint32_t rms_failed_half(HVX_VectorPred safe
#if 0 && defined(DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK)
                                       , HVX_Vector v_lane_bits
#endif
                                       ) {
#ifdef DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK
    HVX_Vector weights;
    memcpy(&weights, rms_lane_bits, sizeof weights);
    HVX_Vector bad = Q6_V_vmux_QVV(safe, Q6_V_vzero(), weights);
#else
    HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(safe), -1);
#endif
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
    return (uint32_t)Q6_R_vextract_VR(bad, 0);
}
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
static int rms_diagnostic_oracle(const uint16_t *x, struct fixed_encoding in,
        const double *gamma, const double *bias, size_t n, double epsilon,
        struct fixed_encoding out, uint16_t *y) {
    struct decoder_fixed_rms_sample *s = fixed_prefill_rms_diagnostic_slot();
    const uint64_t mark = fixed_ticks_now();
    const int rc = fixed_rmsnorm(x, in, gamma, bias, n, epsilon, out, y);
    ++s->whole_rows; s->fallback_lanes += n;
    s->fallback_ticks += fixed_ticks_now() - mark;
    return rc;
}
#define RMS_ORIGINAL rms_diagnostic_oracle
#else
#define RMS_ORIGINAL fixed_rmsnorm
#endif
#if defined(DECODER_BLOCK_FIXED_T512_RMS_HVX_SUM) || defined(DECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE)
static __attribute__((noinline)) double rms_exact_root(
        const struct fixed_prefill_rms_work *r, const uint16_t *x) {
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
    struct decoder_fixed_rms_sample *s = fixed_prefill_rms_diagnostic_slot();
    const uint64_t mark = fixed_ticks_now();
#endif
    double exact_sum = 0.0;
    for (size_t i = 0; i < HIDDEN; ++i) {
        const double value = ((double)x[i] + r->in.offset) * r->in.scale;
        exact_sum += value * value;
    }
    const double root = sqrt(exact_sum / (double)HIDDEN + r->epsilon);
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
    ++s->exact_roots; s->root_ticks += fixed_ticks_now() - mark;
#endif
    return root;
}
#endif
static __attribute__((noinline)) void rms_fallback_32(
        const struct fixed_prefill_rms_work *r, const uint16_t *x, size_t base,
        double root,
#ifdef DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK
        uint32_t failed,
#else
        const int32_t *flags,
#endif
        uint16_t *y) {
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
    struct decoder_fixed_rms_sample *s = fixed_prefill_rms_diagnostic_slot();
    const uint64_t mark = fixed_ticks_now();
    const uint64_t before = s->fallback_lanes;
    ++s->helper_calls;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK
    while (failed) {
        const size_t lane = (size_t)__builtin_ctz((unsigned int)failed);
        failed &= failed - 1u;
        {
#else
    for (size_t lane = 0; lane < 32; ++lane) {
        if (!flags[lane]) {
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
            ++s->fallback_lanes;
#endif
            const size_t i = base + lane;
            const double input = ((double)x[i] + r->in.offset) * r->in.scale;
            const double value = input / root * r->gamma[i] + r->bias[i];
            const double code = floor(value / r->out.scale - r->out.offset);
            y[i] = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
        }
    }
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
    if (s->fallback_lanes == before) ++s->empty_helpers;
#ifdef DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK
    s->inspected_lanes += s->fallback_lanes - before;
#else
    s->inspected_lanes += 32;
#endif
    s->fallback_ticks += fixed_ticks_now() - mark;
#endif
}
#endif
#endif

#if !defined(FIXED_PREFILL_FAKE_PIPELINE) || defined(DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS)
#ifndef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
static
#endif
#ifndef RMS_ORIGINAL
#define RMS_ORIGINAL fixed_rmsnorm
#endif
int fixed_prefill_rms_part(const void *context, size_t first, size_t rows) {
    const struct fixed_prefill_rms_work *r = context;
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
    struct decoder_fixed_rms_sample *diag = fixed_prefill_rms_diagnostic_slot();
    const uint64_t worker_mark = fixed_ticks_now();
    if (!diag) return -1;
    diag->rows += rows;
#endif
#if defined(DECODER_BLOCK_FIXED_T512_RMS_HVX) && defined(__HVX__)
    if (!r || !r->x || !r->gamma || !r->bias || !r->gamma_f || !r->bias_f || !r->y ||
        !isfinite(r->in.scale) || !(r->in.scale > 0.0) ||
        !isfinite(r->out.scale) || !(r->out.scale > 0.0) ||
        !isfinite(r->epsilon) || !(r->epsilon > 0.0)) return -1;
    if (r->in.offset < -65535 || r->in.offset > 0 || r->out.offset < -65535 || r->out.offset > 0 ||
        !rms_normal_params(r)) {
        for (size_t row = first; row < first + rows; ++row)
            if (RMS_ORIGINAL(r->x + row * HIDDEN, r->in, r->gamma, r->bias, HIDDEN,
                              r->epsilon, r->out, r->y + row * HIDDEN)) return -1;
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
        diag->worker_ticks += fixed_ticks_now() - worker_mark;
#endif
        return 0;
    }
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one = Q6_V_vsplat_R(1);
#ifdef DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK
    (void)one;
#endif
    const HVX_Vector offset = Q6_V_vsplat_R(r->in.offset);
    const HVX_Vector limit = Q6_V_vsplat_R(rms_float_bits(65535.0f));
#ifdef DECODER_BLOCK_FIXED_T512_RMS_CENTERED
    (void)limit;
    const int32_t out_k = -r->out.offset;
#ifndef DECODER_BLOCK_FIXED_T512_RMS_NATIVE_QF32
    const HVX_Vector v_out_k = Q6_V_vsplat_R(out_k);
    const HVX_Vector v_max_code = Q6_V_vsplat_R(65535);
    const HVX_Vector lo_lim_f = Q6_V_vsplat_R(rms_float_bits((float)(-out_k)));
    const HVX_Vector hi_lim_f = Q6_V_vsplat_R(rms_float_bits((float)(65535 - out_k)));
#endif
#endif
#if defined(DECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD) && !defined(DECODER_BLOCK_FIXED_T512_RMS_NATIVE_QF32)
    const HVX_Vector one_f = Q6_V_vsplat_R(rms_float_bits(1.0f));
    const HVX_Vector err_scale = Q6_V_vsplat_R(rms_float_bits(0x1.8p-20f));  /* 24 * 2^-24 = 12q */
    const HVX_Vector err_floor = Q6_V_vsplat_R(rms_float_bits(0x1p-12f));    /* interior [0,1] & zero bound */
    const HVX_Vector err_hi_floor = Q6_V_vsplat_R(rms_float_bits(0x1p-6f));  /* 65535 saturation threshold rounding */
    const HVX_Vector err_cap = Q6_V_vsplat_R(rms_float_bits(0.25f));
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
#elif !defined(DECODER_BLOCK_FIXED_T512_RMS_NATIVE_QF32)
    const HVX_Vector low_margin = Q6_V_vsplat_R(rms_float_bits(0.125f));
    const HVX_Vector high_margin = Q6_V_vsplat_R(rms_float_bits(0.875f));
    const HVX_Vector high_bound = Q6_V_vsplat_R(rms_float_bits(65534.875f));
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector mag_limit = Q6_V_vsplat_R(rms_float_bits(131072.0f));
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_HVX_SUM
    if (r->in.offset < -65535 || r->in.offset > 0) return -1;
    const HVX_Vector mask16 = Q6_V_vsplat_R(0xffff);
    const double scale_sq = r->in.scale * r->in.scale;
#if 0 && defined(DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK)
    const HVX_Vector v_lane_bits = *(const HVX_Vector *)rms_lane_bits;
#endif
#endif
    for (size_t row = first; row < first + rows; ++row) {
        const uint16_t *x = r->x + row * HIDDEN;
        uint16_t *y = r->y + row * HIDDEN;
#ifdef DECODER_BLOCK_FIXED_T512_RMS_HVX_SUM
        HVX_Vector sum_lo = zero, sum_hi = zero;
        for (size_t col = 0; col < HIDDEN; col += 64) {
            HVX_Vector packed;
            memcpy(&packed, x + col, sizeof packed);
            const HVX_VectorPair expanded = Q6_Wuw_vunpack_Vuh(packed);
            const HVX_Vector a0 = Q6_Vw_vabs_Vw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(expanded), offset));
            const HVX_Vector a1 = Q6_Vw_vabs_Vw(Q6_Vw_vadd_VwVw(Q6_V_hi_W(expanded), offset));
            const HVX_Vector abs_u16 = Q6_Vuh_vpack_VwVw_sat(a1, a0);
            const HVX_VectorPair sq = Q6_Wuw_vmpy_VuhVuh(abs_u16, abs_u16);
            const HVX_Vector sq_lo = Q6_V_lo_W(sq), sq_hi = Q6_V_hi_W(sq);
            sum_lo = Q6_Vw_vadd_VwVw(sum_lo, Q6_V_vand_VV(sq_lo, mask16));
            sum_hi = Q6_Vw_vadd_VwVw(sum_hi, Q6_Vuw_vlsr_VuwR(sq_lo, 16));
            sum_lo = Q6_Vw_vadd_VwVw(sum_lo, Q6_V_vand_VV(sq_hi, mask16));
            sum_hi = Q6_Vw_vadd_VwVw(sum_hi, Q6_Vuw_vlsr_VuwR(sq_hi, 16));
        }
        uint32_t lo_lanes[32] __attribute__((aligned(128)));
        uint32_t hi_lanes[32] __attribute__((aligned(128)));
        *(HVX_Vector *)lo_lanes = sum_lo;
        *(HVX_Vector *)hi_lanes = sum_hi;
        uint64_t total_lo = 0, total_hi = 0;
        for (size_t lane = 0; lane < 32; ++lane) {
            total_lo += lo_lanes[lane];
            total_hi += hi_lanes[lane];
        }
        const uint64_t sum_sq = total_lo + (total_hi << 16);
        const double sum = (double)sum_sq * scale_sq;
        const double root = sqrt(sum / (double)HIDDEN + r->epsilon);
#elif defined(DECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE)
        const double root = rms_exact_root(r, x);
#else
        double sum = 0.0;
        for (size_t i = 0; i < HIDDEN; ++i) {
            const double value = ((double)x[i] + r->in.offset) * r->in.scale;
            sum += value * value;
        }
        const double root = sqrt(sum / (double)HIDDEN + r->epsilon);
#endif
        if (!isfinite(root) || !(root > 0.0)) {
            if (RMS_ORIGINAL(x, r->in, r->gamma, r->bias, HIDDEN, r->epsilon, r->out, y)) return -1;
            continue;
        }
        const float row_scale = (float)((r->in.scale / root) / r->out.scale);
        /* |centered| <= 65535: first product < 2^48, second < 2^81;
         * every nonzero product is >= 2^-65, safely above underflow. */
        if (!isfinite(row_scale) || !(row_scale >= 0x1p-32f && row_scale <= 0x1p32f)) {
            if (RMS_ORIGINAL(x, r->in, r->gamma, r->bias, HIDDEN, r->epsilon, r->out, y)) return -1;
            continue;
        }
#if defined(DECODER_BLOCK_FIXED_T512_RMS_HVX_SUM) && !defined(DECODER_BLOCK_FIXED_T512_RMS_NATIVE_QF32)
        double exact_root = root;
        int exact_root_ready = 0;
#endif
        const HVX_Vector scale = Q6_V_vsplat_R(rms_float_bits(row_scale));
#if defined(DECODER_BLOCK_FIXED_T512_RMS_NATIVE_QF32) && defined(DECODER_BLOCK_FIXED_T512_RMS_CENTERED)
        /* Hardware-native HVX qf32 RMSNorm (subject to single-precision rounding/cancellation budget).
         * Splat loop-invariant constants AFTER per-row sqrt()/calls so none are spilled across calls.
         * Floor from trunc-toward-zero: subtract 1 iff (float)trunc(cl) > cl, so exact negative
         * integers (e.g. -1.0f) and -0.0f are NOT decremented (R16-P1-01). */
        const HVX_Vector v_zero = Q6_V_vzero();
        const HVX_Vector v_off = Q6_V_vsplat_R(r->in.offset);
        const HVX_Vector v_k = Q6_V_vsplat_R(out_k);
        const HVX_Vector v_max = Q6_V_vsplat_R(65535);
        const HVX_Vector v_lo_f = Q6_V_vsplat_R(rms_float_bits((float)(-out_k)));
        const HVX_Vector v_hi_f = Q6_V_vsplat_R(rms_float_bits((float)(65535 - out_k)));
        const float *const gamma_f = r->gamma_f;
        const float *const bias_f = r->bias_f;
        for (size_t col = 0; col < HIDDEN; col += 64) {
            HVX_Vector packed;
            memcpy(&packed, x + col, sizeof packed);
            const HVX_VectorPair expanded = Q6_Wuw_vunpack_Vuh(packed);
            const HVX_Vector l0 = Q6_V_lo_W(expanded), l1 = Q6_V_hi_W(expanded);
            HVX_Vector g0, b0, g1, b1;
            memcpy(&g0, gamma_f + col, sizeof g0);
            memcpy(&b0, bias_f + col, sizeof b0);
            memcpy(&g1, gamma_f + col + 32, sizeof g1);
            memcpy(&b1, bias_f + col + 32, sizeof b1);

            const HVX_Vector prod0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(l0, v_off)), scale)), g0));
            const HVX_Vector est0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(prod0, b0));
            const HVX_Vector cl0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(est0, v_lo_f), v_hi_f);
            const HVX_Vector tr0 = Q6_Vw_equals_Vsf(cl0);
            const HVX_Vector ic0 = Q6_Vw_vsub_VwVw(tr0,
                Q6_V_vand_QR(Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vw(tr0), cl0), 1));
            const HVX_Vector int0 = Q6_Vw_vmin_VwVw(v_max, Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vadd_VwVw(ic0, v_k)));

            const HVX_Vector prod1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(l1, v_off)), scale)), g1));
            const HVX_Vector est1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(prod1, b1));
            const HVX_Vector cl1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(est1, v_lo_f), v_hi_f);
            const HVX_Vector tr1 = Q6_Vw_equals_Vsf(cl1);
            const HVX_Vector ic1 = Q6_Vw_vsub_VwVw(tr1,
                Q6_V_vand_QR(Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vw(tr1), cl1), 1));
            const HVX_Vector int1 = Q6_Vw_vmin_VwVw(v_max, Q6_Vw_vmax_VwVw(v_zero, Q6_Vw_vadd_VwVw(ic1, v_k)));

            const HVX_Vector out_v = Q6_Vuh_vpack_VwVw_sat(int1, int0);
            memcpy(y + col, &out_v, sizeof out_v);
        }
#elif defined(DECODER_BLOCK_FIXED_T512_RMS_OPT) && defined(DECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD)
        for (size_t col = 0; col < HIDDEN; col += 64) {
            HVX_Vector packed;
            memcpy(&packed, x + col, sizeof packed);
            const HVX_VectorPair expanded = Q6_Wuw_vunpack_Vuh(packed);
            const HVX_Vector l0 = Q6_V_lo_W(expanded), l1 = Q6_V_hi_W(expanded);
            HVX_Vector g0, b0, g1, b1;
            memcpy(&g0, r->gamma_f + col, sizeof g0);
            memcpy(&b0, r->bias_f + col, sizeof b0);
            memcpy(&g1, r->gamma_f + col + 32, sizeof g1);
            memcpy(&b1, r->bias_f + col + 32, sizeof b1);

            const HVX_Vector prod0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(l0, offset)), scale)), g0));
            const HVX_Vector est0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(prod0, b0));
#ifdef DECODER_BLOCK_FIXED_T512_RMS_CENTERED
            const HVX_Vector cl0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(est0, lo_lim_f), hi_lim_f);
            const HVX_Vector ic0 = Q6_Vw_vsub_VwVw(Q6_Vw_equals_Vsf(cl0),
                Q6_V_vand_QR(Q6_Q_vcmp_gt_VsfVsf(zero, est0), 1));
            const HVX_Vector int0 = Q6_Vw_vmin_VwVw(v_max_code, Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(ic0, v_out_k)));
            const HVX_Vector frac0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(est0, Q6_Vsf_equals_Vw(ic0)));
            const HVX_Vector mag0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                Q6_V_vand_VV(prod0, abs_mask), Q6_V_vand_VV(b0, abs_mask)));
            const HVX_Vector err0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(mag0, err_scale)), err_floor));
            const HVX_Vector err0_b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(err0, err_hi_floor));
            HVX_VectorPred in0 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(frac0, err0),
                Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(one_f, err0)), frac0));
            in0 = Q6_Q_and_QQ(in0, Q6_Q_vcmp_gt_VsfVsf(est0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(lo_lim_f, err0_b))));
            in0 = Q6_Q_and_QQ(in0, Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hi_lim_f, err0_b)), est0));
            const HVX_VectorPred sat0 = Q6_Q_or_QQ(
                Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(lo_lim_f, err0_b)), est0),
                Q6_Q_vcmp_gt_VsfVsf(est0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hi_lim_f, err0_b))));
            const HVX_VectorPred safe0 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(err_cap, err0), Q6_Q_or_QQ(in0, sat0));

            const HVX_Vector prod1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(l1, offset)), scale)), g1));
            const HVX_Vector est1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(prod1, b1));
            const HVX_Vector cl1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(est1, lo_lim_f), hi_lim_f);
            const HVX_Vector ic1 = Q6_Vw_vsub_VwVw(Q6_Vw_equals_Vsf(cl1),
                Q6_V_vand_QR(Q6_Q_vcmp_gt_VsfVsf(zero, est1), 1));
            const HVX_Vector int1 = Q6_Vw_vmin_VwVw(v_max_code, Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(ic1, v_out_k)));
            const HVX_Vector frac1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(est1, Q6_Vsf_equals_Vw(ic1)));
            const HVX_Vector mag1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                Q6_V_vand_VV(prod1, abs_mask), Q6_V_vand_VV(b1, abs_mask)));
            const HVX_Vector err1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(mag1, err_scale)), err_floor));
            const HVX_Vector err1_b = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(err1, err_hi_floor));
            HVX_VectorPred in1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(frac1, err1),
                Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(one_f, err1)), frac1));
            in1 = Q6_Q_and_QQ(in1, Q6_Q_vcmp_gt_VsfVsf(est1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(lo_lim_f, err1_b))));
            in1 = Q6_Q_and_QQ(in1, Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(hi_lim_f, err1_b)), est1));
            const HVX_VectorPred sat1 = Q6_Q_or_QQ(
                Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(lo_lim_f, err1_b)), est1),
                Q6_Q_vcmp_gt_VsfVsf(est1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(hi_lim_f, err1_b))));
            const HVX_VectorPred safe1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(err_cap, err1), Q6_Q_or_QQ(in1, sat1));
#else
            const HVX_Vector int0 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(est0, zero), limit));
            const HVX_Vector frac0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(est0, Q6_Vsf_equals_Vw(int0)));
            const HVX_Vector mag0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                Q6_V_vand_VV(prod0, abs_mask), Q6_V_vand_VV(b0, abs_mask)));
            const HVX_Vector err0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(mag0, err_scale)), err_floor));
            const HVX_Vector err0_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(err0, err_hi_floor));
            HVX_VectorPred in0 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(frac0, err0),
                Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(one_f, err0)), frac0));
            in0 = Q6_Q_and_QQ(in0, Q6_Q_vcmp_gt_VsfVsf(est0, err0));
            in0 = Q6_Q_and_QQ(in0, Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(limit, err0_hi)), est0));
            const HVX_VectorPred sat0 = Q6_Q_or_QQ(
                Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(zero, err0)), est0),
                Q6_Q_vcmp_gt_VsfVsf(est0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(limit, err0_hi))));
            const HVX_VectorPred safe0 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(err_cap, err0), Q6_Q_or_QQ(in0, sat0));

            const HVX_Vector prod1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(l1, offset)), scale)), g1));
            const HVX_Vector est1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(prod1, b1));
            const HVX_Vector int1 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(est1, zero), limit));
            const HVX_Vector frac1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(est1, Q6_Vsf_equals_Vw(int1)));
            const HVX_Vector mag1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                Q6_V_vand_VV(prod1, abs_mask), Q6_V_vand_VV(b1, abs_mask)));
            const HVX_Vector err1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(mag1, err_scale)), err_floor));
            const HVX_Vector err1_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(err1, err_hi_floor));
            HVX_VectorPred in1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(frac1, err1),
                Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(one_f, err1)), frac1));
            in1 = Q6_Q_and_QQ(in1, Q6_Q_vcmp_gt_VsfVsf(est1, err1));
            in1 = Q6_Q_and_QQ(in1, Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(limit, err1_hi)), est1));
            const HVX_VectorPred sat1 = Q6_Q_or_QQ(
                Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(zero, err1)), est1),
                Q6_Q_vcmp_gt_VsfVsf(est1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(limit, err1_hi))));
            const HVX_VectorPred safe1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(err_cap, err1), Q6_Q_or_QQ(in1, sat1));
#endif

            const HVX_Vector packed_out = Q6_Vuh_vpack_VwVw_sat(int1, int0);
            memcpy(y + col, &packed_out, sizeof packed_out);

            HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_and_QQ(safe0, safe1)), -1);
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
            if (__builtin_expect(Q6_R_vextract_VR(bad, 0) != 0, 0)) {
#ifdef DECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK
#if 0 && defined(DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK)
                const uint32_t failed0 = rms_failed_half(safe0, v_lane_bits);
                const uint32_t failed1 = rms_failed_half(safe1, v_lane_bits);
#else
                const uint32_t failed0 = rms_failed_half(safe0);
                const uint32_t failed1 = rms_failed_half(safe1);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
                diag->skipped_helpers += (!failed0) + (!failed1);
#endif
#endif
#ifndef DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK
                int32_t flags[32] __attribute__((aligned(128)));
                *(HVX_Vector *)flags = Q6_V_vmux_QVV(safe0, one, zero);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_HVX_SUM
                if (!exact_root_ready) {
                    exact_root = rms_exact_root(r, x);
                    exact_root_ready = 1;
                    if (!isfinite(exact_root) || !(exact_root > 0.0)) {
                        if (RMS_ORIGINAL(x, r->in, r->gamma, r->bias, HIDDEN,
                                          r->epsilon, r->out, y)) return -1;
                        goto original_row;
                    }
                }
#ifdef FIXED_PREFILL_MUTATION_RMS_NEW_ROOT_FALLBACK
                const double fallback_root = root;
#else
                const double fallback_root = exact_root;
#endif
#elif defined(DECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE) && defined(FIXED_PREFILL_MUTATION_RMS_NEW_ROOT_FALLBACK)
                uint64_t mut_sq = 0;
                for (size_t mi = 0; mi < HIDDEN; ++mi) {
                    const int64_t mc = (int64_t)x[mi] + r->in.offset;
                    mut_sq += (uint64_t)(mc * mc);
                }
                const double fallback_root = sqrt(((double)mut_sq * (r->in.scale * r->in.scale)) / (double)HIDDEN + r->epsilon);
#else
                const double fallback_root = root;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK
                if (failed0) rms_fallback_32(r, x, col, fallback_root, failed0, y);
                if (failed1) rms_fallback_32(r, x, col + 32, fallback_root, failed1, y);
#elif defined(DECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK)
                if (failed0) rms_fallback_32(r, x, col, fallback_root, flags, y);
                if (failed1) {
                    *(HVX_Vector *)flags = Q6_V_vmux_QVV(safe1, one, zero);
                    rms_fallback_32(r, x, col + 32, fallback_root, flags, y);
                }
#else
                rms_fallback_32(r, x, col, fallback_root, flags, y);
                *(HVX_Vector *)flags = Q6_V_vmux_QVV(safe1, one, zero);
                rms_fallback_32(r, x, col + 32, fallback_root, flags, y);
#endif
            }
        }
#else
        for (size_t col = 0; col < HIDDEN; col += 64) {
            HVX_Vector packed;
            memcpy(&packed, x + col, sizeof packed);
            const HVX_VectorPair expanded = Q6_Wuw_vunpack_Vuh(packed);
            const HVX_Vector lanes[2] = {Q6_V_lo_W(expanded), Q6_V_hi_W(expanded)};
            for (size_t part = 0; part < 2; ++part) {
                const size_t base = col + 32 * part;
                HVX_Vector g, b;
                memcpy(&g, r->gamma_f + base, sizeof g);
                memcpy(&b, r->bias_f + base, sizeof b);
                const HVX_Vector centered = Q6_Vw_vadd_VwVw(lanes[part], offset);
                const HVX_Vector xv = Q6_Vsf_equals_Vw(centered);
                const HVX_Vector scaled = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv, scale));
                const HVX_Vector product = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scaled, g));
                const HVX_Vector estimate = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(product, b));
                const HVX_Vector clamped = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(estimate, zero), limit);
                const HVX_Vector integer = Q6_Vw_equals_Vsf(clamped);
                const HVX_Vector fractional = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vsub_VsfVsf(estimate, Q6_Vsf_equals_Vw(integer)));
#ifdef DECODER_BLOCK_FIXED_T512_RMS_DYNAMIC_GUARD
                const HVX_Vector mag = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                    Q6_V_vand_VV(product, abs_mask), Q6_V_vand_VV(b, abs_mask)));
                const HVX_Vector err = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(mag, err_scale)), err_floor));
                const HVX_Vector err_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(err, err_hi_floor));
                const HVX_Vector hi_frac = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(one_f, err));
                const HVX_Vector hi_lim = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(limit, err_hi));
                const HVX_Vector sat_lo_bound = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(zero, err));
                const HVX_Vector sat_hi_bound = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(limit, err_hi));
                HVX_VectorPred interior = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(fractional, err),
                                                      Q6_Q_vcmp_gt_VsfVsf(hi_frac, fractional));
                interior = Q6_Q_and_QQ(interior, Q6_Q_vcmp_gt_VsfVsf(estimate, err));
                interior = Q6_Q_and_QQ(interior, Q6_Q_vcmp_gt_VsfVsf(hi_lim, estimate));
                const HVX_VectorPred sat_safe = Q6_Q_or_QQ(
                    Q6_Q_vcmp_gt_VsfVsf(sat_lo_bound, estimate),
                    Q6_Q_vcmp_gt_VsfVsf(estimate, sat_hi_bound));
                HVX_VectorPred safe = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(err_cap, err),
                                                  Q6_Q_or_QQ(interior, sat_safe));
#else
                HVX_VectorPred safe = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(fractional, low_margin),
                                                  Q6_Q_vcmp_gt_VsfVsf(high_margin, fractional));
                safe = Q6_Q_and_QQ(safe, Q6_Q_vcmp_gt_VsfVsf(estimate, low_margin));
                safe = Q6_Q_and_QQ(safe, Q6_Q_vcmp_gt_VsfVsf(high_bound, estimate));
                const HVX_Vector mag = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                    Q6_V_vand_VV(product, abs_mask), Q6_V_vand_VV(b, abs_mask)));
                safe = Q6_Q_and_QQ(safe, Q6_Q_vcmp_gt_VsfVsf(mag_limit, mag));
#endif
                const HVX_Vector packed_out = Q6_Vuh_vpack_VwVw_sat(integer, integer);
                memcpy(y + base, &packed_out, 32 * sizeof(*y));
                HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(safe), -1);
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
                if (Q6_R_vextract_VR(bad, 0)) {
                    int32_t flags[32] __attribute__((aligned(128)));
                    *(HVX_Vector *)flags = Q6_V_vmux_QVV(safe, one, zero);
#ifdef DECODER_BLOCK_FIXED_T512_RMS_HVX_SUM
                    if (!exact_root_ready) {
                        double exact_sum = 0.0;
                        for (size_t i = 0; i < HIDDEN; ++i) {
                            const double value = ((double)x[i] + r->in.offset) * r->in.scale;
                            exact_sum += value * value;
                        }
                        exact_root = sqrt(exact_sum / (double)HIDDEN + r->epsilon);
                        exact_root_ready = 1;
                        if (!isfinite(exact_root) || !(exact_root > 0.0)) {
                            if (fixed_rmsnorm(x, r->in, r->gamma, r->bias, HIDDEN,
                                              r->epsilon, r->out, y)) return -1;
                            goto original_row;
                        }
                    }
#ifdef FIXED_PREFILL_MUTATION_RMS_NEW_ROOT_FALLBACK
                    const double fallback_root = root;
#else
                    const double fallback_root = exact_root;
#endif
#else
                    const double fallback_root = root;
#endif
                    for (size_t lane = 0; lane < 32; ++lane) {
                        if (!flags[lane]) {
                            const size_t i = base + lane;
                            const double input = ((double)x[i] + r->in.offset) * r->in.scale;
                            const double value = input / fallback_root * r->gamma[i] + r->bias[i];
                            const double code = floor(value / r->out.scale - r->out.offset);
                            y[i] = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
                        }
                    }
                }
            }
        }
#endif
#if defined(DECODER_BLOCK_FIXED_T512_RMS_HVX_SUM) && !defined(DECODER_BLOCK_FIXED_T512_RMS_NATIVE_QF32)
original_row: ;
#endif
    }
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
    diag->worker_ticks += fixed_ticks_now() - worker_mark;
#endif
    return 0;
#else
    for (size_t row = first; row < first + rows; ++row)
        if (fixed_rmsnorm(r->x + row * HIDDEN, r->in, r->gamma, r->bias, HIDDEN,
                          r->epsilon, r->out, r->y + row * HIDDEN)) return -1;
    return 0;
#endif
}

struct rope_work {
    const uint16_t *x, *cos, *sin;
    const float *sign;
    const struct fixed_rope_encodings *encoding;
    size_t heads;
    const uint16_t *map;
    uint16_t *output;
};

#ifndef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
static
#endif
int fixed_prefill_rope_part(const void *context, size_t first, size_t rows) {
    const struct rope_work *r = context;
    const size_t at = first * r->heads * DECODER_BLOCK_HEAD;
    const size_t angle = first * DECODER_BLOCK_HEAD;
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_MAP
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_HVX
    return fixed_prefill_rope_rows_mapped_signs(r->x + at, rows, r->heads, r->cos + angle,
                                                r->sin + angle, r->sign, r->encoding, r->map,
                                                r->sign[0], r->sign[32], r->output + at);
#else
    return fixed_prefill_rope_rows_mapped(r->x + at, rows, r->heads, r->cos + angle,
                                          r->sin + angle, r->sign, r->encoding, r->map, r->output + at);
#endif
#else
    return fixed_prefill_rope_rows(r->x + at, rows, r->heads, r->cos + angle,
                                   r->sin + angle, r->sign, r->encoding, r->output + at);
#endif
}

#endif

#ifndef FIXED_PREFILL_FAKE_PIPELINE
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && \
    DECODER_BLOCK_FIXED_T512_DUMP != FIXED_T512_DUMP_Q_ROPE && \
    DECODER_BLOCK_FIXED_T512_DUMP != FIXED_T512_DUMP_QK && \
    DECODER_BLOCK_FIXED_T512_DUMP != FIXED_T512_DUMP_ATTENTION_PROBS && \
    DECODER_BLOCK_FIXED_T512_DUMP != FIXED_T512_DUMP_AV
static void dump_rows(struct fixed_prefill *p, size_t first, const uint16_t *source, size_t width) {
    memcpy(p->dump + first * width, source, (size_t)TILE * width * sizeof(*source));
}
#endif

#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && \
    (DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_Q_ROPE || \
     DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_AV)
static void dump_head_major(struct fixed_prefill *p, size_t first, const uint16_t *source, size_t heads) {
    for (size_t head = 0; head < heads; ++head)
        for (size_t row = 0; row < TILE; ++row)
            memcpy(p->dump + (head * ROWS + first + row) * 64,
                   source + (row * heads + head) * 64, 64 * sizeof(*source));
}
#endif

#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && \
    (DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_QK || \
     DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_ATTENTION_PROBS)
static void dump_attention(struct fixed_prefill *p, size_t first, const uint16_t *source) {
    for (size_t head = 0; head < HEADS; ++head)
        memcpy(p->dump + (head * ROWS + first) * ROWS,
               source + head * TILE * ROWS, (size_t)TILE * ROWS * sizeof(*source));
}
#endif

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
int fixed_prefill_proj_pipeline_publish(void *ctx, const int32_t *blocks,
                                        size_t col_begin, size_t col_end) {
    struct proj_pipeline_ctx *pipe = ctx;
    if (!pipe || !blocks) return -1;
    const int idx = __atomic_load_n(&pipe->ready_chunks, __ATOMIC_RELAXED);
    if (idx < 0 || idx >= PROJ_PIPE_MAX_CHUNKS || col_begin >= col_end ||
        col_end > pipe->width || (col_begin & 31) || (col_end & 31)) return -1;
    if (!idx) {
        if (col_begin) return -1;
        pipe->blocks = blocks;
    } else if (col_begin != pipe->col_end[idx - 1]) {
        return -1;
    }
#ifndef FIXED_PREFILL_MUTATION_PROJ_PIPE_REWRITE
    if (idx && pipe->blocks != blocks) return -1;
#else
    pipe->blocks = blocks;
#endif
    pipe->col_begin[idx] = col_begin;
    pipe->col_end[idx] = col_end;
    __atomic_store_n(&pipe->ready_chunks, idx + 1, __ATOMIC_RELEASE);
    return 0;
}

int fixed_prefill_proj_pipeline_worker(const void *context, int worker_idx, int worker_count) {
    const struct proj_pipeline_ctx *pipe = context;
    const size_t count = pipe->rows / (size_t)worker_count;
    const size_t extra = pipe->rows % (size_t)worker_count;
    const size_t w = (size_t)worker_idx;
    const size_t first = w * count + (w < extra ? w : extra);
    const size_t length = count + (w < extra);
    if (!length) return 0;
    const size_t row_off = first * pipe->width;
    int next = 0;
    for (;;) {
        const int ready = __atomic_load_n(&pipe->ready_chunks, __ATOMIC_ACQUIRE);
        if (next < ready) {
            if (project_soa_blocks_direct_range(
                    pipe->blocks + row_off, length, pipe->width,
                    pipe->col_begin[next], pipe->col_end[next],
                    pipe->out, pipe->channels, pipe->soa, pipe->codes + row_off))
                return -1;
            ++next;
            continue;
        }
        if (__atomic_load_n(&pipe->producer_done, __ATOMIC_ACQUIRE)) {
            const int final_ready = __atomic_load_n(&pipe->ready_chunks, __ATOMIC_ACQUIRE);
            while (next < final_ready) {
                if (project_soa_blocks_direct_range(
                        pipe->blocks + row_off, length, pipe->width,
                        pipe->col_begin[next], pipe->col_end[next],
                        pipe->out, pipe->channels, pipe->soa, pipe->codes + row_off))
                    return -1;
                ++next;
            }
            return next > 0 && pipe->col_end[next - 1] == pipe->width ? 0 : -1;
        }
    }
}
#endif

static int project(struct fixed_prefill *p, int op, const uint16_t *input, size_t rows,
                   struct fixed_encoding in, struct fixed_encoding out, uint16_t *codes) {
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
    (void)in;
    struct proj_pipeline_ctx *pipe = &p->proj_pipe;
    pipe->blocks = NULL;
    pipe->channels = p->project_op[op];
    pipe->soa = &p->project_soa[op];
    pipe->out = out;
    pipe->rows = rows;
    pipe->width = p->c.weights[op].rows;
    pipe->codes = codes;
    pipe->ready_chunks = 0;
    pipe->producer_done = 0;
    FIXED_MEASURE_START(hmx_mark);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
    if (fixed_prefill_hmx_pack_activation_parallel(p->hmx, p->projector, op, input, rows)) return -1;
#endif
    if (fixed_pool_bg_begin(p->projector, FIXED_BG_OP_PROJ_PIPE, pipe)) {
        fixed_prefill_hmx_projection_end(p->hmx);
        return -1;
    }
    const int hmx_rc = fixed_prefill_hmx_project_blocks_stream(p->hmx, op, input, rows, pipe);
    __atomic_store_n(&pipe->producer_done, 1, __ATOMIC_RELEASE);
    FIXED_MEASURE_END(QKV_BIAS_WORK, hmx_mark);
    FIXED_MEASURE_START(requant_mark);
    const int bg_rc = fixed_pool_bg_join(p->projector);
    FIXED_MEASURE_END(ROPE_WORK, requant_mark);
    return (hmx_rc || bg_rc) ? -1 : 0;
#elif defined(DECODER_BLOCK_FIXED_T512_PROJ_DIRECT)
    (void)in;
    FIXED_MEASURE_START(direct_project_mark);
    const int result = fixed_prefill_hmx_project_codes(p->hmx, op, input, rows,
                                                       p->project_op[op], out, codes);
    FIXED_MEASURE_END(QKV_BIAS_WORK, direct_project_mark);
    return result;
#else
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    const int32_t *sum = NULL;
#else
    const int64_t *sum = NULL;
#endif
#ifndef DECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE
    FIXED_MEASURE_START(hmx_mark);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    if (fixed_prefill_hmx_project_blocks(p->hmx, op, input, rows, &sum)) return -1;
#else
    if (fixed_prefill_hmx_project(p->hmx, op, input, rows, &sum)) return -1;
#endif
#ifndef DECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE
    FIXED_MEASURE_END(QKV_BIAS_WORK, hmx_mark);
#endif
    FIXED_MEASURE_START(requant_mark);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_CACHED
    (void)in;
#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
    const struct requant_rows work = {.sum = sum, .channels = p->project_op[op], .out = out,
                                      .width = p->c.weights[op].rows,
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE
                                      .scratch = NULL,
#else
                                      .scratch = p->project_stage,
#endif
                                      .codes = codes
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX)
                                      , .soa = &p->project_soa[op]
#endif
    };
    const int result = fixed_pool_prefill_rows(p->projector, rows, FIXED_PREFILL_ROWS_REQUANT, &work);
#else
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_HVX
    const int result = project_soa_blocks(sum, rows, p->c.weights[op].rows, out,
                                          p->project_op[op], &p->project_soa[op],
                                          p->project_stage, (size_t)FFN_ROWS * FFN, codes);
#else
    const int result = fixed_prefill_project_blocks_prepared(
        sum, rows, p->c.weights[op].rows, out, p->project_op[op], p->project_stage,
        (size_t)FFN_ROWS * FFN, codes);
#endif
#else
    const int result = fixed_prefill_project_prepared(sum, rows, p->c.weights[op].rows, out,
                                                       p->project_op[op], p->project_stage,
                                                       (size_t)FFN_ROWS * FFN, codes);
#endif
#endif
#else
    const int result = fixed_prefill_project_codes(sum, fixed_prefill_hmx_row_sums(p->hmx, op),
                                                    p->c.weights[op].scales, rows,
                                                    p->c.weights[op].rows, in, out, codes);
#endif
    FIXED_MEASURE_END(ROPE_WORK, requant_mark);
    return result;
#endif
}

static int rms_rows(struct fixed_prefill *p, const uint16_t *x, struct fixed_encoding in,
                    const double *gamma, const double *bias, int rms_index, double epsilon,
                    struct fixed_encoding out, uint16_t *y) {
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
    fixed_prefill_rms_diagnostic_stage((unsigned)rms_index);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_HVX
    const float *gamma_f = p->rms_params + (size_t)rms_index * 2u * HIDDEN;
    const float *bias_f = gamma_f + HIDDEN;
    const struct fixed_prefill_rms_work work = {x, gamma, bias, gamma_f, bias_f, in, out, epsilon, y};
#else
    (void)rms_index;
    const struct fixed_prefill_rms_work work = {x, gamma, bias, in, out, epsilon, y};
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
    return fixed_pool_prefill_rows(p->projector, TILE, FIXED_PREFILL_ROWS_RMS, &work);
#else
    (void)p;
    return fixed_prefill_rms_part(&work, 0, TILE);
#endif
}

static int rope_rows(struct fixed_prefill *p, const uint16_t *x, size_t first, size_t heads,
                     const struct fixed_rope_encodings *encoding, const uint16_t *map, uint16_t *output) {
    const struct rope_work work = {x, p->c.cos + first * DECODER_BLOCK_HEAD,
                                   p->c.sin + first * DECODER_BLOCK_HEAD, p->c.rope_sign,
                                   encoding, heads, map, output};
#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
    return fixed_pool_prefill_rows(p->projector, TILE, FIXED_PREFILL_ROWS_ROPE, &work);
#else
    return fixed_prefill_rope_part(&work, 0, TILE);
#endif
}

#if defined(DECODER_BLOCK_FIXED_T512_ADD_PARALLEL) && defined(DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS)
struct fixed_prefill_add_work {
    const uint16_t *a, *b;
    struct fixed_encoding ea, eb, out;
    size_t width;
    int broadcast_b;
    uint16_t *y;
};

int fixed_prefill_add_part(const void *context, size_t first, size_t length) {
    const struct fixed_prefill_add_work *w = context;
    if (!w || !w->a || !w->b || !w->y || !w->width || !length) return -1;
    const size_t off = first * w->width;
    const size_t count = length * w->width;
    fixed_add(w->a + off, w->ea, w->broadcast_b ? w->b : w->b + off, w->eb,
              w->broadcast_b ? w->width : count, count, w->out, w->y + off);
    return 0;
}

static int add_rows_parallel(struct fixed_prefill *p, const uint16_t *a, struct fixed_encoding ea,
                             const uint16_t *b, struct fixed_encoding eb, int broadcast_b,
                             size_t rows, size_t width, struct fixed_encoding out, uint16_t *y) {
    const struct fixed_prefill_add_work work = {a, b, ea, eb, out, width, broadcast_b, y};
    return fixed_pool_prefill_rows(p->projector, rows, FIXED_PREFILL_ROWS_ADD, &work);
}
#endif

static int run_attention_tile(struct fixed_prefill *p, const float *input, size_t first, size_t local) {
    const struct fixed_prefill_config *c = &p->c;
    const struct fixed_encoding *t = c->tensor;
    const int tile = (int)(first / TILE);
#define STAGE(name) do { int status_ = stage_gate(tile, FIXED_PREFILL_STAGE_##name); if (status_) return status_; } while (0)
    STAGE(ENCODE);
#if defined(DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL) && \
    (!defined(FIXED_RMSNORM_INPUT_MUTATION) || FIXED_RMSNORM_INPUT_MUTATION != 1)
    if (fixed_prefill_encode_parallel_checked(p->projector, input, TILE, HIDDEN,
                                              t[FIXED_PREFILL_HIDDEN_IN], p->hidden)) return DECODER_BLOCK_RESOURCE;
#else
    if (fixed_prefill_encode_rows(input, TILE, HIDDEN, t[FIXED_PREFILL_HIDDEN_IN], p->hidden)) return DECODER_BLOCK_RESOURCE;
#endif
    FIXED_LAP(MIDDLE);
    STAGE(RMS1);
    if (rms_rows(p, p->hidden, t[FIXED_PREFILL_HIDDEN_IN], c->gamma1, c->bias1, 0,
                 c->epsilon, t[FIXED_PREFILL_RMS1], p->rms)) return DECODER_BLOCK_FORMAT;
    FIXED_LAP(PREP);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_RMS1
    dump_rows(p, first, p->rms, HIDDEN);
    return DECODER_BLOCK_OK;
#endif
    STAGE(QKV);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    if (fixed_prefill_hmx_projection_begin(p->hmx)) return DECODER_BLOCK_RESOURCE;
#endif
    const int qkv_failed =
        project(p, FIXED_PREFILL_Q, p->rms, TILE, t[FIXED_PREFILL_RMS1], t[FIXED_PREFILL_Q_MATMUL_SPLIT], p->q) ||
        project(p, FIXED_PREFILL_K, p->rms, TILE, t[FIXED_PREFILL_RMS1], t[FIXED_PREFILL_K_MATMUL_SPLIT], p->k) ||
        project(p, FIXED_PREFILL_V, p->rms, TILE, t[FIXED_PREFILL_RMS1], t[FIXED_PREFILL_V_MATMUL_SPLIT], p->v);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    fixed_prefill_hmx_projection_end(p->hmx);
#endif
    if (qkv_failed) return fixed_prefill_hmx_faulted(p->hmx) ? DECODER_BLOCK_ENGINE_FAULT : DECODER_BLOCK_RESOURCE;
    FIXED_LAP(PROJECT);
#if defined(DECODER_BLOCK_FIXED_T512_ADD_PARALLEL) && defined(DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS)
    if (add_rows_parallel(p, p->q, t[FIXED_PREFILL_Q_MATMUL_SPLIT], c->q_bias, c->q_bias_encoding, 1,
                          TILE, HIDDEN, t[FIXED_PREFILL_Q_CODE], p->q)) return DECODER_BLOCK_RESOURCE;
#else
    fixed_add(p->q, t[FIXED_PREFILL_Q_MATMUL_SPLIT], c->q_bias, c->q_bias_encoding, HIDDEN, (size_t)TILE * HIDDEN, t[FIXED_PREFILL_Q_CODE], p->q);
#endif
    fixed_add(p->k, t[FIXED_PREFILL_K_MATMUL_SPLIT], c->k_bias, c->k_bias_encoding, KV, (size_t)TILE * KV, t[FIXED_PREFILL_K_CODE], p->k);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_V
    fixed_add(p->v, t[FIXED_PREFILL_V_MATMUL_SPLIT], c->v_bias, c->v_bias_encoding, KV,
              (size_t)TILE * KV, t[FIXED_PREFILL_V_CODE], p->o);
    dump_rows(p, first, p->o, KV);
    return DECODER_BLOCK_OK;
#endif
    fixed_add(p->v, t[FIXED_PREFILL_V_MATMUL_SPLIT], c->v_bias, c->v_bias_encoding, KV, (size_t)TILE * KV, t[FIXED_PREFILL_V_OUT], p->v);
    FIXED_LAP(ATTENTION);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_Q
    dump_rows(p, first, p->q, HIDDEN);
    return DECODER_BLOCK_OK;
#elif defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_K
    dump_rows(p, first, p->k, KV);
    return DECODER_BLOCK_OK;
#endif
    STAGE(ROPE);
    const struct fixed_rope_encodings qr = {t[FIXED_PREFILL_Q_CODE], t[FIXED_PREFILL_Q_ROPE_SWAP],
        t[FIXED_PREFILL_Q_ROPE_SIGNED], t[FIXED_PREFILL_COS], t[FIXED_PREFILL_SIN],
        t[FIXED_PREFILL_Q_ROPE_COS], t[FIXED_PREFILL_Q_ROPE_SIN], t[FIXED_PREFILL_Q_ROPE], FIXED_ROPE_ROW_MAJOR};
    const struct fixed_rope_encodings kr = {t[FIXED_PREFILL_K_CODE], t[FIXED_PREFILL_K_ROPE_SWAP],
        t[FIXED_PREFILL_K_ROPE_SIGNED], t[FIXED_PREFILL_COS], t[FIXED_PREFILL_SIN],
        t[FIXED_PREFILL_K_ROPE_COS], t[FIXED_PREFILL_K_ROPE_SIN], t[FIXED_PREFILL_K_OUT], FIXED_ROPE_ROW_MAJOR};
    const uint16_t *q_map = NULL, *k_map = NULL;
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_MAP
    q_map = p->rope_map;
    k_map = p->rope_map + 2u * 65536u;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_INPLACE
    if (rope_rows(p, p->q, first, HEADS, &qr, q_map, p->q)) return DECODER_BLOCK_RESOURCE;
#else
    if (rope_rows(p, p->q, first, HEADS, &qr, q_map, p->o)) return DECODER_BLOCK_RESOURCE;
    memcpy(p->q, p->o, (size_t)TILE * HIDDEN * sizeof(*p->q));
#endif
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_Q_ROPE
    dump_head_major(p, first, p->q, HEADS);
    return DECODER_BLOCK_OK;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_INPLACE
    if (rope_rows(p, p->k, first, 2, &kr, k_map, p->k)) return DECODER_BLOCK_RESOURCE;
#else
    if (rope_rows(p, p->k, first, 2, &kr, k_map, p->o)) return DECODER_BLOCK_RESOURCE;
    memcpy(p->k, p->o, (size_t)TILE * KV * sizeof(*p->k));
#endif
    FIXED_LAP(BIAS_ROPE);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_K_OUT
    dump_rows(p, first, p->k, KV);
    return DECODER_BLOCK_OK;
#endif
    if (
        fixed_prefill_narrow_kv_rows(p->k, p->v, TILE, t[FIXED_PREFILL_K_OUT], c->k8,
                                     t[FIXED_PREFILL_V_OUT], c->v8,
                                     p->key8 + first * KV, p->value8 + first * KV)) return DECODER_BLOCK_RESOURCE;
    memcpy(p->all_key + first * KV, p->k, (size_t)TILE * KV * sizeof(*p->k));
    memcpy(p->all_value + first * KV, p->v, (size_t)TILE * KV * sizeof(*p->v));
#ifdef __HVX__
    for (size_t row = 0; row < TILE; ++row) {
        const HVX_Vector vk = *(const HVX_Vector *)(p->key8 + (first + row) * KV);
        const HVX_VectorPair uh = Q6_Wuh_vunpack_Vub(vk);
        const HVX_VectorPair g0 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(uh));
        const HVX_VectorPair g1 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(uh));
        HVX_Vector s0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(g0), Q6_V_hi_W(g0));
        HVX_Vector s1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(g1), Q6_V_hi_W(g1));
        s0 = Q6_Vw_vadd_VwVw(s0, Q6_V_vror_VR(s0, 64));
        s1 = Q6_Vw_vadd_VwVw(s1, Q6_V_vror_VR(s1, 64));
        s0 = Q6_Vw_vadd_VwVw(s0, Q6_V_vror_VR(s0, 32));
        s1 = Q6_Vw_vadd_VwVw(s1, Q6_V_vror_VR(s1, 32));
        s0 = Q6_Vw_vadd_VwVw(s0, Q6_V_vror_VR(s0, 16));
        s1 = Q6_Vw_vadd_VwVw(s1, Q6_V_vror_VR(s1, 16));
        s0 = Q6_Vw_vadd_VwVw(s0, Q6_V_vror_VR(s0, 8));
        s1 = Q6_Vw_vadd_VwVw(s1, Q6_V_vror_VR(s1, 8));
        s0 = Q6_Vw_vadd_VwVw(s0, Q6_V_vror_VR(s0, 4));
        s1 = Q6_Vw_vadd_VwVw(s1, Q6_V_vror_VR(s1, 4));
        p->key_sum[(first + row) * 2 + 0] = Q6_R_vextract_VR(s0, 0);
        p->key_sum[(first + row) * 2 + 1] = Q6_R_vextract_VR(s1, 0);
    }
#else
    for (size_t row = 0; row < TILE; ++row)
        for (size_t group = 0; group < 2; ++group) {
            int32_t sum = 0;
            for (size_t d = 0; d < 64; ++d) sum += p->key8[(first + row) * KV + group * 64 + d];
            p->key_sum[(first + row) * 2 + group] = sum;
        }
#endif
    FIXED_LAP(KV_CONVERT);
    STAGE(QK);
    FIXED_MEMORY_BEGIN(tile, QK);
#if defined(DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE) && \
    (!defined(DECODER_BLOCK_FIXED_T512_DUMP) || DECODER_BLOCK_FIXED_T512_DUMP != FIXED_T512_DUMP_QK)
#ifdef DECODER_BLOCK_FIXED_T512_QK_PIPELINE
    if (fixed_prefill_hmx_qk_score_pipelined(p->hmx, p->projector, p->q, TILE, first, p->key8,
                                             p->key_sum, t[FIXED_PREFILL_Q_ROPE], c->k8,
                                             t[FIXED_PREFILL_QK], p->score_table, p->score))
        return DECODER_BLOCK_RESOURCE;
#else
    if (fixed_prefill_hmx_qk_score(p->hmx, p->q, TILE, first, p->key8, p->key_sum,
                                   t[FIXED_PREFILL_Q_ROPE], c->k8, t[FIXED_PREFILL_QK],
                                   p->score_table, p->score)) return DECODER_BLOCK_RESOURCE;
#endif
    FIXED_MEMORY_END(QK);
    FIXED_LAP(QK_WORK);
    FIXED_MEMORY_BEGIN(tile, SCORE);
    FIXED_MEMORY_END(SCORE);
#else
    if (fixed_prefill_hmx_qk(p->hmx, p->q, TILE, first, p->key8, p->key_sum,
                             t[FIXED_PREFILL_Q_ROPE], c->k8, t[FIXED_PREFILL_QK], p->qk)) return DECODER_BLOCK_RESOURCE;
    FIXED_MEMORY_END(QK);
    FIXED_LAP(QK_WORK);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_QK
    dump_attention(p, first, p->qk);
    return DECODER_BLOCK_OK;
#endif
    FIXED_MEMORY_BEGIN(tile, SCORE);
#ifdef DECODER_BLOCK_FIXED_T512_SCORE_LUT
    if (fixed_prefill_qk_score_lookup(p->qk, TILE, first, p->score_table, p->score)) return DECODER_BLOCK_RESOURCE;
#else
    const struct fixed_prefill_qk_postprocess_contract post = {
        t[FIXED_PREFILL_QK], t[FIXED_PREFILL_ATTENTION_SCALE], t[FIXED_PREFILL_SCALED_QK],
        t[FIXED_PREFILL_SCALED_QK_NFC], t[FIXED_PREFILL_MASK], t[FIXED_PREFILL_MASK_NFC],
        t[FIXED_PREFILL_MASKED_QK], t[FIXED_PREFILL_MASKED_QK_NCF], c->attention_scale_code};
    if (fixed_prefill_qk_postprocess(p->qk, TILE, first, &post, p->score)) return DECODER_BLOCK_RESOURCE;
#endif
    FIXED_MEMORY_END(SCORE);
    FIXED_LAP(SCALE_MASK_WORK);
#endif
    STAGE(SOFTMAX);
    FIXED_MEMORY_BEGIN(tile, SOFTMAX);
#if defined(DECODER_BLOCK_FIXED_T512_AV_PANEL) && \
    (!defined(DECODER_BLOCK_FIXED_T512_DUMP) || DECODER_BLOCK_FIXED_T512_DUMP != FIXED_T512_DUMP_ATTENTION_PROBS)
#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_NATIVE_QF32
    const struct fixed_av_panel av_panel = {
        (uint8_t *)p->probability, p->probability_sums, first,
        (float)(t[FIXED_PREFILL_MASKED_QK_NCF].scale * 1.4426950408889634)
    };
#else
    const struct fixed_av_panel av_panel = {(uint8_t *)p->probability, p->probability_sums, first};
#endif
    if (fixed_pool_prefill_softmax_av_panel(p->projector, p->score, p->exp, p->exp_entries,
                                            1, &av_panel)) return DECODER_BLOCK_RESOURCE;
#else
    if (fixed_pool_prefill_softmax_tile(p->projector, p->score, TILE, first, p->exp,
                                        p->exp_entries, 1, p->probability)) return DECODER_BLOCK_RESOURCE;
#endif
    FIXED_MEMORY_END(SOFTMAX);
    FIXED_LAP(SOFTMAX_WORK);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_ATTENTION_PROBS
    dump_attention(p, first, p->probability);
    return DECODER_BLOCK_OK;
#endif
    STAGE(AV);
    FIXED_MEMORY_BEGIN(tile, AV);
#if defined(DECODER_BLOCK_FIXED_T512_AV_PANEL) && \
    (!defined(DECODER_BLOCK_FIXED_T512_DUMP) || DECODER_BLOCK_FIXED_T512_DUMP != FIXED_T512_DUMP_ATTENTION_PROBS)
    if (fixed_prefill_hmx_av_panel(p->hmx, &av_panel, p->value8,
                                   t[FIXED_PREFILL_ATTENTION_PROBS], c->v8,
                                   t[FIXED_PREFILL_AV], p->av)) return DECODER_BLOCK_RESOURCE;
#else
    if (fixed_prefill_hmx_av(p->hmx, p->probability, TILE, first, p->value8,
                             t[FIXED_PREFILL_ATTENTION_PROBS], c->v8, t[FIXED_PREFILL_AV], p->av)) return DECODER_BLOCK_RESOURCE;
#endif
    FIXED_MEMORY_END(AV);
    FIXED_LAP(AV_WORK);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_AV
    dump_head_major(p, first, p->av, HEADS);
    return DECODER_BLOCK_OK;
#endif
    STAGE(O);
    if (project(p, FIXED_PREFILL_O, p->av, TILE, t[FIXED_PREFILL_O_IN_2D], t[FIXED_PREFILL_O_CODE], p->o))
        return fixed_prefill_hmx_faulted(p->hmx) ? DECODER_BLOCK_ENGINE_FAULT : DECODER_BLOCK_RESOURCE;
    FIXED_LAP(PROJECT);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_O
    dump_rows(p, first, p->o, HIDDEN);
    return DECODER_BLOCK_OK;
#endif
    uint16_t *residual = p->residual + local * HIDDEN;
    uint16_t *rms2 = p->rms + (FFN_ROWS > TILE ? TILE + local : 0) * HIDDEN;
    STAGE(RESIDUAL1);
    FIXED_MEASURE_START(residual1_mark);
#if defined(DECODER_BLOCK_FIXED_T512_ADD_PARALLEL) && defined(DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS)
    if (add_rows_parallel(p, p->o, t[FIXED_PREFILL_O_CODE], p->hidden, t[FIXED_PREFILL_HIDDEN_IN], 0,
                          TILE, HIDDEN, t[FIXED_PREFILL_RESIDUAL1], residual)) return DECODER_BLOCK_RESOURCE;
#else
    fixed_add(p->o, t[FIXED_PREFILL_O_CODE], p->hidden, t[FIXED_PREFILL_HIDDEN_IN], (size_t)TILE * HIDDEN,
              (size_t)TILE * HIDDEN, t[FIXED_PREFILL_RESIDUAL1], residual);
#endif
    FIXED_MEASURE_END(RESIDUAL1_WORK, residual1_mark);
    FIXED_LAP(MIDDLE);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_RESIDUAL1
    dump_rows(p, first, residual, HIDDEN);
    return DECODER_BLOCK_OK;
#endif
    STAGE(RMS2);
    if (rms_rows(p, residual, t[FIXED_PREFILL_RESIDUAL1], c->gamma2, c->bias2, 1,
                 c->epsilon, t[FIXED_PREFILL_RMS2], rms2)) return DECODER_BLOCK_FORMAT;
    FIXED_LAP(PREP);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_RMS2
    dump_rows(p, first, rms2, HIDDEN);
    return DECODER_BLOCK_OK;
#endif
#undef STAGE
    return DECODER_BLOCK_OK;
}

#if !defined(DECODER_BLOCK_FIXED_T512_DUMP) || DECODER_BLOCK_FIXED_T512_DUMP > FIXED_T512_DUMP_RMS2
static int run_ffn_group(struct fixed_prefill *p, size_t first) {
    const struct fixed_encoding *t = p->c.tensor;
    const uint16_t *rms2 = p->rms + (FFN_ROWS > TILE ? TILE : 0) * HIDDEN;
#define STAGE(name) do { \
    for (size_t row_ = first; row_ < first + FFN_ROWS; row_ += TILE) { \
        int status_ = stage_gate((int)(row_ / TILE), FIXED_PREFILL_STAGE_##name); \
        if (status_) return status_; \
    } \
} while (0)
    STAGE(GATE_UP);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    if (fixed_prefill_hmx_projection_begin(p->hmx)) return DECODER_BLOCK_RESOURCE;
#endif
    const int gate_up_failed =
        project(p, FIXED_PREFILL_GATE, rms2, FFN_ROWS, t[FIXED_PREFILL_RMS2], t[FIXED_PREFILL_GATE_CODE], p->gate) ||
        project(p, FIXED_PREFILL_UP, rms2, FFN_ROWS, t[FIXED_PREFILL_RMS2], t[FIXED_PREFILL_UP_CODE], p->up);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    fixed_prefill_hmx_projection_end(p->hmx);
#endif
    if (gate_up_failed) return fixed_prefill_hmx_faulted(p->hmx) ? DECODER_BLOCK_ENGINE_FAULT : DECODER_BLOCK_RESOURCE;
    FIXED_LAP(PROJECT);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_GATE
    dump_rows(p, first, p->gate, FFN);
    return DECODER_BLOCK_OK;
#elif defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_UP
    dump_rows(p, first, p->up, FFN);
    return DECODER_BLOCK_OK;
#endif
    STAGE(SWIGLU);
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT
    uint16_t *vtcm_scratch = NULL;
    const uint16_t *vtcm_silu = fixed_prefill_hmx_swiglu_vtcm(p->hmx, &vtcm_scratch);
    if (!vtcm_silu || !vtcm_scratch) return DECODER_BLOCK_RESOURCE;
    const struct fixed_prefill_swiglu_work swiglu = {
        p->gate, p->up, vtcm_silu, t[FIXED_PREFILL_SILU], t[FIXED_PREFILL_UP_CODE],
        t[FIXED_PREFILL_SILU_PRODUCT], p->product, vtcm_scratch};
#else
    const struct fixed_prefill_swiglu_work swiglu = {
        p->gate, p->up, p->silu, t[FIXED_PREFILL_SILU], t[FIXED_PREFILL_UP_CODE],
        t[FIXED_PREFILL_SILU_PRODUCT], p->product};
#endif
    if (fixed_pool_prefill_rows(p->projector, FFN_ROWS, FIXED_PREFILL_ROWS_SWIGLU, &swiglu))
        return DECODER_BLOCK_RESOURCE;
#else
    if (fixed_prefill_swiglu_hvx(p->gate, p->up, (size_t)FFN_ROWS * FFN, p->silu,
                                 t[FIXED_PREFILL_SILU], t[FIXED_PREFILL_UP_CODE],
                                 t[FIXED_PREFILL_SILU_PRODUCT], p->product)) return DECODER_BLOCK_RESOURCE;
#endif
    FIXED_LAP(SWIGLU);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_SILU_PRODUCT
    dump_rows(p, first, p->product, FFN);
    return DECODER_BLOCK_OK;
#endif
    STAGE(DOWN);
    if (project(p, FIXED_PREFILL_DOWN, p->product, FFN_ROWS, t[FIXED_PREFILL_SILU_PRODUCT], t[FIXED_PREFILL_DOWN_CODE], p->o))
        return fixed_prefill_hmx_faulted(p->hmx) ? DECODER_BLOCK_ENGINE_FAULT : DECODER_BLOCK_RESOURCE;
    FIXED_LAP(PROJECT);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_DOWN
    dump_rows(p, first, p->o, HIDDEN);
    return DECODER_BLOCK_OK;
#endif
    STAGE(RESIDUAL2);
    FIXED_MEASURE_START(residual2_mark);
#if defined(DECODER_BLOCK_FIXED_T512_ADD_PARALLEL) && defined(DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS)
    if (add_rows_parallel(p, p->o, t[FIXED_PREFILL_DOWN_CODE], p->residual, t[FIXED_PREFILL_RESIDUAL1], 0,
                          FFN_ROWS, HIDDEN, t[FIXED_PREFILL_HIDDEN_OUT], p->all_hidden + first * HIDDEN))
        return DECODER_BLOCK_RESOURCE;
#else
    fixed_add(p->o, t[FIXED_PREFILL_DOWN_CODE], p->residual, t[FIXED_PREFILL_RESIDUAL1], (size_t)FFN_ROWS * HIDDEN,
              (size_t)FFN_ROWS * HIDDEN, t[FIXED_PREFILL_HIDDEN_OUT], p->all_hidden + first * HIDDEN);
#endif
    FIXED_MEASURE_END(RESIDUAL2_WORK, residual2_mark);
    FIXED_LAP(MIDDLE);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_HIDDEN_OUT
    dump_rows(p, first, p->all_hidden + first * HIDDEN, HIDDEN);
    return DECODER_BLOCK_OK;
#endif
#undef STAGE
    return DECODER_BLOCK_OK;
}
#endif
#else
#if defined(DECODER_BLOCK_FIXED_T512_ADD_PARALLEL) && defined(DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS)
struct fixed_prefill_add_work {
    const uint16_t *a, *b;
    struct fixed_encoding ea, eb, out;
    size_t width;
    int broadcast_b;
    uint16_t *y;
};

int fixed_prefill_add_part(const void *context, size_t first, size_t length) {
    const struct fixed_prefill_add_work *w = context;
    if (!w || !w->a || !w->b || !w->y || !w->width || !length) return -1;
    const size_t off = first * w->width;
    const size_t count = length * w->width;
    fixed_add(w->a + off, w->ea, w->broadcast_b ? w->b : w->b + off, w->eb,
              w->broadcast_b ? w->width : count, count, w->out, w->y + off);
    return 0;
}

static int add_rows_parallel(struct fixed_prefill *p, const uint16_t *a, struct fixed_encoding ea,
                             const uint16_t *b, struct fixed_encoding eb, int broadcast_b,
                             size_t rows, size_t width, struct fixed_encoding out, uint16_t *y) {
    const struct fixed_prefill_add_work work = {a, b, ea, eb, out, width, broadcast_b, y};
    return fixed_pool_prefill_rows(p->projector, rows, FIXED_PREFILL_ROWS_ADD, &work);
}
#endif

static int run_attention_tile(struct fixed_prefill *p, const float *input, size_t first, size_t local) {
    (void)input;
    (void)local;
    const int tile = (int)(first / TILE);
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    const int last_stage = FIXED_T512_DUMP_STAGE < FIXED_PREFILL_STAGE_RMS2
        ? FIXED_T512_DUMP_STAGE : FIXED_PREFILL_STAGE_RMS2;
#else
    const int last_stage = FIXED_PREFILL_STAGE_RMS2;
#endif
    for (int stage = 0; stage <= last_stage; ++stage) {
        const int status = stage_gate(tile, stage);
        if (status) return status;
    }
    for (size_t i = 0; i < (size_t)TILE * KV; ++i) {
        p->all_key[first * KV + i] = (uint16_t)(32768 + tile);
        p->all_value[first * KV + i] = (uint16_t)(32768 - tile);
    }
    return DECODER_BLOCK_OK;
}

#if !defined(DECODER_BLOCK_FIXED_T512_DUMP) || DECODER_BLOCK_FIXED_T512_DUMP > FIXED_T512_DUMP_RMS2
static int run_ffn_group(struct fixed_prefill *p, size_t first) {
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    const int last_stage = FIXED_T512_DUMP_STAGE;
#else
    const int last_stage = FIXED_PREFILL_STAGE_COUNT - 1;
#endif
    for (int stage = FIXED_PREFILL_STAGE_GATE_UP; stage <= last_stage; ++stage) {
        for (size_t row = first; row < first + FFN_ROWS; row += TILE) {
            const int status = stage_gate((int)(row / TILE), stage);
            if (status) return status;
        }
    }
    for (size_t row = first; row < first + FFN_ROWS; ++row)
        for (size_t col = 0; col < HIDDEN; ++col)
            p->all_hidden[row * HIDDEN + col] = (uint16_t)(32768 + row / TILE);
    return DECODER_BLOCK_OK;
}
#endif
#endif

int fixed_prefill_run(struct fixed_prefill *p, const float *hidden,
                      uint16_t *hidden_stage, uint16_t *key_stage, uint16_t *value_stage) {
    if (!p || !hidden || !hidden_stage || !key_stage || !value_stage) return DECODER_BLOCK_ARGUMENT;
    // R11-P1-02 / R13-P1-01: Reject any compute before touching RMS, ACTPAR, or VTCM if faulted or non-READY.
    if (fixed_prefill_faulted(p)) return DECODER_BLOCK_ENGINE_FAULT;
    if (p->lifecycle != FIXED_PREFILL_READY) return DECODER_BLOCK_ARGUMENT;
#ifdef DECODER_BLOCK_FIXED_T512_MEMORY_TRACE
    memset(&fixed_memory_trace, 0, sizeof(fixed_memory_trace));
    fixed_memory_tile = 0;
#endif
#ifdef FIXED_PREFILL_TEST_HOOKS
    trace_count = 0;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    p->dump_ready = 0;
#endif
#if defined(DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL) && \
    (!defined(FIXED_RMSNORM_INPUT_MUTATION) || FIXED_RMSNORM_INPUT_MUTATION != 1)
    if (p->projector) {
        const int check_rc = fixed_prefill_check_finite_parallel(p->projector, hidden, ROWS, HIDDEN);
        if (check_rc) return check_rc == -2 ? DECODER_BLOCK_NONFINITE : DECODER_BLOCK_RESOURCE;
    } else {
        for (size_t i = 0; i < (size_t)ROWS * HIDDEN; ++i)
            if (!isfinite(hidden[i])) return DECODER_BLOCK_NONFINITE;
    }
#endif
#if defined(DECODER_BLOCK_FIXED_T512_KV_PANELS) && !defined(FIXED_PREFILL_FAKE_PIPELINE)
    if (fixed_prefill_hmx_attention_begin(p->hmx)) return DECODER_BLOCK_RESOURCE;
#endif
    int status = DECODER_BLOCK_OK;
    for (size_t first = 0; first < ROWS && !status; first += FFN_ROWS) {
        for (size_t local = 0; local < FFN_ROWS && !status; local += TILE)
            status = run_attention_tile(p, hidden + (first + local) * HIDDEN, first + local, local);
#if !defined(DECODER_BLOCK_FIXED_T512_DUMP) || DECODER_BLOCK_FIXED_T512_DUMP > FIXED_T512_DUMP_RMS2
        if (!status) status = run_ffn_group(p, first);
#endif
    }
#if defined(DECODER_BLOCK_FIXED_T512_KV_PANELS) && !defined(FIXED_PREFILL_FAKE_PIPELINE)
    fixed_prefill_hmx_attention_end(p->hmx);
#endif
    if (status) return status;
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    p->dump_ready = 1;
    return DECODER_BLOCK_DIAGNOSTIC_STOP;
#endif
    memcpy(hidden_stage, p->all_hidden, (size_t)ROWS * HIDDEN * sizeof(*hidden_stage));
    memcpy(key_stage, p->all_key, (size_t)ROWS * KV * sizeof(*key_stage));
    memcpy(value_stage, p->all_value, (size_t)ROWS * KV * sizeof(*value_stage));
    FIXED_LAP(COMMIT);
    return DECODER_BLOCK_OK;
}

#ifdef DECODER_BLOCK_FIXED_T512_DUMP
const uint16_t *fixed_prefill_dump(const struct fixed_prefill *p, size_t *count) {
    if (!p || !count || !p->dump_ready) return NULL;
    *count = FIXED_T512_DUMP_CODES;
    return p->dump;
}
#endif
