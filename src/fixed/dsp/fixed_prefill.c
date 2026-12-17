#include "fixed_prefill.h"

#include "decoder_block.h"
#include "fixed_kernels.h"
#include "fixed_prefill_kernels.h"
#include "fixed_prefill_softmax.h"

#ifndef __hexagon__
#include <malloc.h>
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { ALIGN = 128, ROWS = DECODER_BLOCK_BATCH, TILE = FIXED_PREFILL_ROWS,
       HIDDEN = DECODER_BLOCK_HIDDEN, KV = DECODER_BLOCK_KV, FFN = DECODER_BLOCK_FFN,
       HEADS = HIDDEN / DECODER_BLOCK_HEAD, SCORE = HEADS * TILE * ROWS };

struct fixed_prefill {
    struct fixed_prefill_config c;
    struct fixed_prefill_hmx *hmx;
    struct fixed_projector *projector;
    uint16_t *all_hidden, *all_key, *all_value;
    uint8_t *key8, *value8;
    int32_t *key_sum;
    uint16_t *hidden, *rms, *q, *k, *v, *qk, *score, *probability, *av, *o, *residual;
    uint16_t *gate, *up, *product, *silu, *exp;
    size_t exp_entries;
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    uint16_t *dump;
    int dump_ready;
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

void fixed_prefill_destroy(struct fixed_prefill *p) {
    if (!p) return;
#ifndef FIXED_PREFILL_FAKE_PIPELINE
    fixed_projector_destroy(p->projector);
    if (p->hmx) fixed_prefill_hmx_unlock(p->hmx);
    fixed_prefill_hmx_destroy(p->hmx);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    release(p->dump);
#endif
    release(p->exp); release(p->silu); release(p->product); release(p->up); release(p->gate);
    release(p->residual); release(p->o); release(p->av); release(p->probability); release(p->score); release(p->qk);
    release(p->v); release(p->k); release(p->q); release(p->rms); release(p->hidden);
    release(p->key_sum); release(p->value8); release(p->key8);
    release(p->all_value); release(p->all_key); release(p->all_hidden);
    release(p);
}

int fixed_prefill_create(const struct fixed_prefill_config *c, struct fixed_prefill **out) {
    if (!out) return DECODER_BLOCK_ARGUMENT;
    *out = NULL;
    if (!validate_config(c)) return DECODER_BLOCK_FORMAT;
    struct fixed_prefill *p = allocate_aligned(1, sizeof(*p));
    if (!p) return DECODER_BLOCK_RESOURCE;
    memset(p, 0, sizeof(*p)); p->c = *c;
#define ALLOC(field, count) do { p->field = allocate_aligned((count), sizeof(*p->field)); if (!p->field) goto resource; } while (0)
    ALLOC(all_hidden, (size_t)ROWS * HIDDEN); ALLOC(all_key, (size_t)ROWS * KV); ALLOC(all_value, (size_t)ROWS * KV);
    ALLOC(key8, (size_t)ROWS * KV); ALLOC(value8, (size_t)ROWS * KV); ALLOC(key_sum, (size_t)ROWS * 2);
    ALLOC(hidden, (size_t)TILE * HIDDEN); ALLOC(rms, (size_t)TILE * HIDDEN); ALLOC(q, (size_t)TILE * HIDDEN);
    ALLOC(k, (size_t)TILE * KV); ALLOC(v, (size_t)TILE * KV); ALLOC(qk, SCORE); ALLOC(score, SCORE);
    ALLOC(probability, SCORE); ALLOC(av, (size_t)TILE * HIDDEN); ALLOC(o, (size_t)TILE * HIDDEN);
    ALLOC(residual, (size_t)TILE * HIDDEN); ALLOC(gate, (size_t)TILE * FFN); ALLOC(up, (size_t)TILE * FFN);
    ALLOC(product, (size_t)TILE * FFN); ALLOC(silu, 65536); ALLOC(exp, 65536);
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
    if (fixed_prefill_silu_table(c->tensor[FIXED_PREFILL_GATE_CODE], c->tensor[FIXED_PREFILL_GATE_SIGMOID],
                                 c->tensor[FIXED_PREFILL_SILU], p->silu, 65536)) goto resource;
    p->exp_entries = fixed_prefill_exp_table(c->tensor[FIXED_PREFILL_MASKED_QK_NCF].scale, p->exp, 65536);
    if (!p->exp_entries) goto resource;
    *out = p;
    return DECODER_BLOCK_OK;
resource:
    fixed_prefill_destroy(p);
    return DECODER_BLOCK_RESOURCE;
}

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

static int project(struct fixed_prefill *p, int op, const uint16_t *input,
                   struct fixed_encoding in, struct fixed_encoding out, uint16_t *codes) {
    const int64_t *sum = NULL;
    if (fixed_prefill_hmx_project(p->hmx, op, input, TILE, &sum)) return -1;
    return fixed_prefill_project_codes(sum, fixed_prefill_hmx_row_sums(p->hmx, op), p->c.weights[op].scales,
                                       TILE, p->c.weights[op].rows, in, out, codes);
}

static int rms_rows(const uint16_t *x, struct fixed_encoding in, const double *gamma, const double *bias,
                    double epsilon, struct fixed_encoding out, uint16_t *y) {
    for (size_t row = 0; row < TILE; ++row)
        if (fixed_rmsnorm(x + row * HIDDEN, in, gamma, bias, HIDDEN, epsilon, out, y + row * HIDDEN)) return -1;
    return 0;
}

static int run_tile(struct fixed_prefill *p, const float *input, size_t first) {
    const struct fixed_prefill_config *c = &p->c;
    const struct fixed_encoding *t = c->tensor;
    const int tile = (int)(first / TILE);
#define STAGE(name) do { int status_ = stage_gate(tile, FIXED_PREFILL_STAGE_##name); if (status_) return status_; } while (0)
    STAGE(ENCODE);
#if defined(DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL) && \
    (!defined(FIXED_RMSNORM_INPUT_MUTATION) || FIXED_RMSNORM_INPUT_MUTATION != 1)
    if (fixed_prefill_encode_parallel(p->projector, input, TILE, HIDDEN,
                                       t[FIXED_PREFILL_HIDDEN_IN], p->hidden)) return DECODER_BLOCK_RESOURCE;
#else
    if (fixed_prefill_encode_rows(input, TILE, HIDDEN, t[FIXED_PREFILL_HIDDEN_IN], p->hidden)) return DECODER_BLOCK_RESOURCE;
#endif
    STAGE(RMS1);
    if (rms_rows(p->hidden, t[FIXED_PREFILL_HIDDEN_IN], c->gamma1, c->bias1,
                 c->epsilon, t[FIXED_PREFILL_RMS1], p->rms)) return DECODER_BLOCK_FORMAT;
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_RMS1
    dump_rows(p, first, p->rms, HIDDEN);
    return DECODER_BLOCK_OK;
#endif
    STAGE(QKV);
    if (project(p, FIXED_PREFILL_Q, p->rms, t[FIXED_PREFILL_RMS1], t[FIXED_PREFILL_Q_MATMUL_SPLIT], p->q) ||
        project(p, FIXED_PREFILL_K, p->rms, t[FIXED_PREFILL_RMS1], t[FIXED_PREFILL_K_MATMUL_SPLIT], p->k) ||
        project(p, FIXED_PREFILL_V, p->rms, t[FIXED_PREFILL_RMS1], t[FIXED_PREFILL_V_MATMUL_SPLIT], p->v)) return DECODER_BLOCK_RESOURCE;
    fixed_add(p->q, t[FIXED_PREFILL_Q_MATMUL_SPLIT], c->q_bias, c->q_bias_encoding, HIDDEN, (size_t)TILE * HIDDEN, t[FIXED_PREFILL_Q_CODE], p->q);
    fixed_add(p->k, t[FIXED_PREFILL_K_MATMUL_SPLIT], c->k_bias, c->k_bias_encoding, KV, (size_t)TILE * KV, t[FIXED_PREFILL_K_CODE], p->k);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_V
    fixed_add(p->v, t[FIXED_PREFILL_V_MATMUL_SPLIT], c->v_bias, c->v_bias_encoding, KV,
              (size_t)TILE * KV, t[FIXED_PREFILL_V_CODE], p->o);
    dump_rows(p, first, p->o, KV);
    return DECODER_BLOCK_OK;
#endif
    fixed_add(p->v, t[FIXED_PREFILL_V_MATMUL_SPLIT], c->v_bias, c->v_bias_encoding, KV, (size_t)TILE * KV, t[FIXED_PREFILL_V_OUT], p->v);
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
    if (fixed_prefill_rope_rows(p->q, TILE, HEADS, c->cos + first * 64, c->sin + first * 64, c->rope_sign, &qr, p->o))
        return DECODER_BLOCK_RESOURCE;
    memcpy(p->q, p->o, (size_t)TILE * HIDDEN * sizeof(*p->q));
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_Q_ROPE
    dump_head_major(p, first, p->q, HEADS);
    return DECODER_BLOCK_OK;
#endif
    if (fixed_prefill_rope_rows(p->k, TILE, 2, c->cos + first * 64, c->sin + first * 64, c->rope_sign, &kr, p->o))
        return DECODER_BLOCK_RESOURCE;
    memcpy(p->k, p->o, (size_t)TILE * KV * sizeof(*p->k));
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
    for (size_t row = 0; row < TILE; ++row)
        for (size_t group = 0; group < 2; ++group) {
            int32_t sum = 0;
            for (size_t d = 0; d < 64; ++d) sum += p->key8[(first + row) * KV + group * 64 + d];
            p->key_sum[(first + row) * 2 + group] = sum;
        }
    STAGE(QK);
    if (fixed_prefill_hmx_qk(p->hmx, p->q, TILE, first, p->key8, p->key_sum,
                             t[FIXED_PREFILL_Q_ROPE], c->k8, t[FIXED_PREFILL_QK], p->qk)) return DECODER_BLOCK_RESOURCE;
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_QK
    dump_attention(p, first, p->qk);
    return DECODER_BLOCK_OK;
#endif
    const struct fixed_prefill_qk_postprocess_contract post = {
        t[FIXED_PREFILL_QK], t[FIXED_PREFILL_ATTENTION_SCALE], t[FIXED_PREFILL_SCALED_QK],
        t[FIXED_PREFILL_SCALED_QK_NFC], t[FIXED_PREFILL_MASK], t[FIXED_PREFILL_MASK_NFC],
        t[FIXED_PREFILL_MASKED_QK], t[FIXED_PREFILL_MASKED_QK_NCF], c->attention_scale_code};
    if (fixed_prefill_qk_postprocess(p->qk, TILE, first, &post, p->score)) return DECODER_BLOCK_RESOURCE;
    STAGE(SOFTMAX);
    if (fixed_pool_prefill_softmax_tile(p->projector, p->score, TILE, first, p->exp,
                                        p->exp_entries, 1, p->probability)) return DECODER_BLOCK_RESOURCE;
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_ATTENTION_PROBS
    dump_attention(p, first, p->probability);
    return DECODER_BLOCK_OK;
#endif
    STAGE(AV);
    if (fixed_prefill_hmx_av(p->hmx, p->probability, TILE, first, p->value8,
                             t[FIXED_PREFILL_ATTENTION_PROBS], c->v8, t[FIXED_PREFILL_AV], p->av)) return DECODER_BLOCK_RESOURCE;
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_AV
    dump_head_major(p, first, p->av, HEADS);
    return DECODER_BLOCK_OK;
#endif
    STAGE(O);
    if (project(p, FIXED_PREFILL_O, p->av, t[FIXED_PREFILL_O_IN_2D], t[FIXED_PREFILL_O_CODE], p->o)) return DECODER_BLOCK_RESOURCE;
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_O
    dump_rows(p, first, p->o, HIDDEN);
    return DECODER_BLOCK_OK;
#endif
    STAGE(RESIDUAL1);
    fixed_add(p->o, t[FIXED_PREFILL_O_CODE], p->hidden, t[FIXED_PREFILL_HIDDEN_IN], (size_t)TILE * HIDDEN,
              (size_t)TILE * HIDDEN, t[FIXED_PREFILL_RESIDUAL1], p->residual);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_RESIDUAL1
    dump_rows(p, first, p->residual, HIDDEN);
    return DECODER_BLOCK_OK;
#endif
    STAGE(RMS2);
    if (rms_rows(p->residual, t[FIXED_PREFILL_RESIDUAL1], c->gamma2, c->bias2,
                 c->epsilon, t[FIXED_PREFILL_RMS2], p->rms)) return DECODER_BLOCK_FORMAT;
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_RMS2
    dump_rows(p, first, p->rms, HIDDEN);
    return DECODER_BLOCK_OK;
#endif
    STAGE(GATE_UP);
    if (project(p, FIXED_PREFILL_GATE, p->rms, t[FIXED_PREFILL_RMS2], t[FIXED_PREFILL_GATE_CODE], p->gate) ||
        project(p, FIXED_PREFILL_UP, p->rms, t[FIXED_PREFILL_RMS2], t[FIXED_PREFILL_UP_CODE], p->up)) return DECODER_BLOCK_RESOURCE;
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_GATE
    dump_rows(p, first, p->gate, FFN);
    return DECODER_BLOCK_OK;
#elif defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_UP
    dump_rows(p, first, p->up, FFN);
    return DECODER_BLOCK_OK;
#endif
    STAGE(SWIGLU);
    if (fixed_prefill_swiglu_hvx(p->gate, p->up, (size_t)TILE * FFN, p->silu,
                                 t[FIXED_PREFILL_SILU], t[FIXED_PREFILL_UP_CODE],
                                 t[FIXED_PREFILL_SILU_PRODUCT], p->product)) return DECODER_BLOCK_RESOURCE;
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_SILU_PRODUCT
    dump_rows(p, first, p->product, FFN);
    return DECODER_BLOCK_OK;
#endif
    STAGE(DOWN);
    if (project(p, FIXED_PREFILL_DOWN, p->product, t[FIXED_PREFILL_SILU_PRODUCT], t[FIXED_PREFILL_DOWN_CODE], p->o)) return DECODER_BLOCK_RESOURCE;
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_DOWN
    dump_rows(p, first, p->o, HIDDEN);
    return DECODER_BLOCK_OK;
#endif
    STAGE(RESIDUAL2);
    fixed_add(p->o, t[FIXED_PREFILL_DOWN_CODE], p->residual, t[FIXED_PREFILL_RESIDUAL1], (size_t)TILE * HIDDEN,
              (size_t)TILE * HIDDEN, t[FIXED_PREFILL_HIDDEN_OUT], p->all_hidden + first * HIDDEN);
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_HIDDEN_OUT
    dump_rows(p, first, p->all_hidden + first * HIDDEN, HIDDEN);
    return DECODER_BLOCK_OK;
#endif
#undef STAGE
    return DECODER_BLOCK_OK;
}
#else
static int run_tile(struct fixed_prefill *p, const float *input, size_t first) {
    (void)input;
    const int tile = (int)(first / TILE);
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    const int last_stage = FIXED_T512_DUMP_STAGE;
#else
    const int last_stage = FIXED_PREFILL_STAGE_COUNT - 1;
#endif
    for (int stage = 0; stage <= last_stage; ++stage) {
        const int status = stage_gate(tile, stage);
        if (status) return status;
    }
    for (size_t i = 0; i < (size_t)TILE * HIDDEN; ++i) p->all_hidden[first * HIDDEN + i] = (uint16_t)(32768 + tile);
    for (size_t i = 0; i < (size_t)TILE * KV; ++i) {
        p->all_key[first * KV + i] = (uint16_t)(32768 + tile);
        p->all_value[first * KV + i] = (uint16_t)(32768 - tile);
    }
    return DECODER_BLOCK_OK;
}
#endif

int fixed_prefill_run(struct fixed_prefill *p, const float *hidden,
                      uint16_t *hidden_stage, uint16_t *key_stage, uint16_t *value_stage) {
    if (!p || !hidden || !hidden_stage || !key_stage || !value_stage) return DECODER_BLOCK_ARGUMENT;
#ifdef FIXED_PREFILL_TEST_HOOKS
    trace_count = 0;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    p->dump_ready = 0;
#endif
    for (size_t first = 0; first < ROWS; first += TILE) {
        const int status = run_tile(p, hidden + first * HIDDEN, first);
        if (status) return status;
    }
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    p->dump_ready = 1;
    return DECODER_BLOCK_DIAGNOSTIC_STOP;
#endif
    memcpy(hidden_stage, p->all_hidden, (size_t)ROWS * HIDDEN * sizeof(*hidden_stage));
    memcpy(key_stage, p->all_key, (size_t)ROWS * KV * sizeof(*key_stage));
    memcpy(value_stage, p->all_value, (size_t)ROWS * KV * sizeof(*value_stage));
    return DECODER_BLOCK_OK;
}

#ifdef DECODER_BLOCK_FIXED_T512_DUMP
const uint16_t *fixed_prefill_dump(const struct fixed_prefill *p, size_t *count) {
    if (!p || !count || !p->dump_ready) return NULL;
    *count = FIXED_T512_DUMP_CODES;
    return p->dump;
}
#endif
