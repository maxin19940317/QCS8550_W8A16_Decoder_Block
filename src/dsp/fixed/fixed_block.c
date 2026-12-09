// RMSNorm, q/k/v, RoPE, attention, o, residual, RMSNorm, SwiGLU, down, residual, in the QNN node order.
#include "fixed_block.h"
#include "fixed_kernels.h"
#include "fixed_profile.h"
#include "fixed_project.h"
#include "../decoder_block.h"
#ifndef __hexagon__
#include <malloc.h>  // memalign; the Hexagon library declares it in stdlib.h.
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum {
    HIDDEN = DECODER_BLOCK_HIDDEN, KV = DECODER_BLOCK_KV, FFN = DECODER_BLOCK_FFN, HEAD = DECODER_BLOCK_HEAD,
    HEADS = HIDDEN / HEAD, KV_HEADS = KV / HEAD, HALF = HEAD / 2, STATEFUL = 0, FIRST = 1, GRAPHS = 2,
    HEADER_BYTES = 40, ENCODING_BYTES = 48, CONSTANT_BYTES = 56,
};

#define TENSORS(X) \
    X(hidden_in) X(rms1) X(q_matmul_split) X(q) X(k_matmul_split) X(k) X(v_matmul_split) X(q_heads) X(k_heads) \
    X(q_rope_swap) X(k_rope_swap) X(q_rope_signed) X(q_rope_cos) X(q_rope_sin) X(q_rope) X(k_rope_signed) \
    X(k_rope_cos) X(k_rope_sin) X(k_out) X(v_out) X(k_expand) X(v_expand) X(qk) X(scaled_qk) \
    X(attention_probs) X(av) X(o_in_2d) X(o) X(residual1) X(rms2) X(gate) X(up) X(gate_sigmoid) X(silu) \
    X(silu_product) X(down) X(hidden_out) X(cos) X(sin)
#define ID(name) T_##name,
enum { TENSORS(ID) TENSOR_COUNT };
#undef ID
#define TEXT(name) #name,
static const char *const tensor_names[] = {TENSORS(TEXT)};
#undef TEXT

// Layout-only nodes: the codes are carried over, so the encodings must be identical.
static const char *const same[][2] = {
    {"q", "q_heads_reshape"}, {"q", "q_heads"}, {"q", "q_rope_hi"}, {"q", "q_rope_lo"}, {"q", "q_rope_swap"},
    {"k", "k_heads_reshape"}, {"k", "k_heads"}, {"k", "k_rope_hi"}, {"k", "k_rope_lo"}, {"k", "k_rope_swap"},
    {"k_out", "k_new_t"}, {"k_out", "k_expand"}, {"v_out", "v_expand"},
    {"av", "av_t"}, {"av", "attn_out"}, {"av", "o_in_2d"},
};

struct graph {
    struct fixed_encoding t[TENSOR_COUNT];
};

struct constant {
    const uint8_t *codes;
    uint32_t dtype, count;
    struct fixed_encoding e;
};

struct scratch {
    uint16_t hidden[HIDDEN], rms[HIDDEN], q_split[HIDDEN], q[HIDDEN], k_split[KV], k[KV], v_split[KV];
    uint16_t swap[HIDDEN], signed_[HIDDEN], by_cos[HIDDEN], by_sin[HIDDEN], q_rope[HIDDEN], k_out[KV], v_out[KV];
    uint16_t qk[DECODER_BLOCK_CAPACITY], scaled[DECODER_BLOCK_CAPACITY], masked[DECODER_BLOCK_CAPACITY];
    uint16_t probabilities[DECODER_BLOCK_CAPACITY];
    uint16_t av[HIDDEN], o[HIDDEN], residual[HIDDEN], gate[FFN], up[FFN], sigmoid[FFN], silu[FFN], product[FFN];
    uint16_t out[HIDDEN];
    float real[FFN];  // Also holds one Softmax row: FFN exceeds DECODER_BLOCK_CAPACITY.
};

struct fixed_block {
    unsigned capacity, rope_first, rope_rows, length;
    float epsilon;
    int has_first;
    struct graph graphs[GRAPHS];
    struct fixed_encoding masked_qk, mask, k8, v8;  // masked_qk and mask exist only with history.
    struct fixed_encoding bias_q, bias_k, bias_v;
    uint16_t q_bias[HIDDEN], k_bias[KV], v_bias[KV], mask_code;
    float gamma1[HIDDEN], gamma2[HIDDEN], norm_bias1[HIDDEN], norm_bias2[HIDDEN], rope_sign[HEAD], attention_scale;
    struct fixed_projection w[7];
    struct fixed_projector *projector;
    uint16_t *cos, *sin, *keys, *values;
    uint8_t *k_narrow, *v_narrow;  // [kv_head][row][head_dim] of the current call.
    struct scratch s;
};

static uint32_t get32(const uint8_t *p) {
    uint32_t value;
    memcpy(&value, p, 4);
    return value;
}

static struct fixed_encoding get_encoding(const uint8_t *scale, const uint8_t *offset) {
    struct fixed_encoding e;
    memcpy(&e.scale, scale, 8);
    memcpy(&e.offset, offset, 4);
    return e;
}

static int valid(struct fixed_encoding e) {
    return isfinite(e.scale) && e.scale > 0;
}

static const uint8_t *find_encoding(const uint8_t *table, uint32_t count, const char *name, uint32_t graph) {
    char key[32] = {0};
    strncpy(key, name, sizeof key - 1);
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *entry = table + (size_t)i * ENCODING_BYTES;
        if (!memcmp(entry, key, sizeof key) && get32(entry + 44) == graph) return entry;
    }
    return NULL;
}

static int read_encoding(const uint8_t *table, uint32_t count, const char *name, uint32_t graph,
                         struct fixed_encoding *e) {
    const uint8_t *entry = find_encoding(table, count, name, graph);
    if (!entry) return DECODER_BLOCK_FORMAT;
    *e = get_encoding(entry + 32, entry + 40);
    return valid(*e) ? DECODER_BLOCK_OK : DECODER_BLOCK_FORMAT;
}

static int equal(struct fixed_encoding a, struct fixed_encoding b) {
    return a.scale == b.scale && a.offset == b.offset;
}

static int read_graph(const uint8_t *table, uint32_t count, uint32_t id, struct graph *g) {
    for (int i = 0; i < TENSOR_COUNT; ++i)
        if (read_encoding(table, count, tensor_names[i], id, &g->t[i])) return DECODER_BLOCK_FORMAT;
    for (size_t i = 0; i < sizeof same / sizeof *same; ++i) {
        struct fixed_encoding a, b;
        if (read_encoding(table, count, same[i][0], id, &a) || read_encoding(table, count, same[i][1], id, &b) ||
            !equal(a, b))
            return DECODER_BLOCK_FORMAT;
    }
    return DECODER_BLOCK_OK;
}

static int find_constant(const uint8_t *data, size_t bytes, uint32_t count, const char *name, uint32_t dtype,
                         uint32_t elements, struct constant *found) {
    char key[32] = {0};
    strncpy(key, name, sizeof key - 1);
    size_t at = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (bytes - at < CONSTANT_BYTES) break;
        const uint8_t *entry = data + at;
        const uint32_t type = get32(entry + 32), n = get32(entry + 36);
        if (type < 1 || type > 3 || n > DECODER_BLOCK_CAPACITY) break;
        const size_t size = (size_t)n << (type - 1), padded = (size + 7) & ~(size_t)7;
        if (bytes - at - CONSTANT_BYTES < padded) break;
        if (!memcmp(entry, key, sizeof key)) {
            found->codes = entry + CONSTANT_BYTES;
            found->dtype = type;
            found->count = n;
            found->e = get_encoding(entry + 40, entry + 48);
            return type == dtype && n == elements && valid(found->e) ? DECODER_BLOCK_OK : DECODER_BLOCK_FORMAT;
        }
        at += CONSTANT_BYTES + padded;
    }
    return DECODER_BLOCK_FORMAT;
}

// Bytes taken by `count` constant records, or 0 if they do not fit.
static size_t constant_span(const uint8_t *data, size_t bytes, uint32_t count) {
    size_t at = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (bytes - at < CONSTANT_BYTES) return 0;
        const uint32_t type = get32(data + at + 32), n = get32(data + at + 36);
        if (type < 1 || type > 3 || n > DECODER_BLOCK_CAPACITY) return 0;
        const size_t padded = (((size_t)n << (type - 1)) + 7) & ~(size_t)7;
        if (bytes - at - CONSTANT_BYTES < padded) return 0;
        at += CONSTANT_BYTES + padded;
    }
    return at;
}

static void real_values(const struct constant *c, float *out) {
    for (uint32_t i = 0; i < c->count; ++i) {
        int32_t code;
        if (c->dtype == 1) {
            code = c->codes[i];
        } else if (c->dtype == 2) {
            uint16_t value;
            memcpy(&value, c->codes + 2 * i, 2);
            code = value;
        } else {
            memcpy(&code, c->codes + 4 * i, 4);
        }
        out[i] = fixed_real(code, c->e);
    }
}

static int load_profile(struct fixed_block *b, const uint8_t *p, size_t bytes) {
    if (bytes < HEADER_BYTES || memcmp(p, "QFX1", 4) || get32(p + 4) != 1) return DECODER_BLOCK_FORMAT;
    b->capacity = get32(p + 8);
    b->rope_first = get32(p + 12);
    b->rope_rows = get32(p + 16);
    const uint32_t encodings = get32(p + 20), constants = get32(p + 24);
    double epsilon;
    memcpy(&epsilon, p + 32, 8);
    b->epsilon = (float)epsilon;
    if ((b->capacity != 512 && b->capacity != DECODER_BLOCK_CAPACITY) || !b->rope_rows ||
        b->rope_rows > b->capacity || b->rope_first > b->capacity - b->rope_rows || !(b->epsilon > 0) ||
        encodings > 256 || constants > 32 || (bytes - HEADER_BYTES) / ENCODING_BYTES < encodings)
        return DECODER_BLOCK_FORMAT;
    const uint8_t *table = p + HEADER_BYTES, *data = table + (size_t)encodings * ENCODING_BYTES;
    const size_t rest = bytes - (size_t)(data - p), span = constant_span(data, rest, constants);
    const size_t rope = (size_t)b->rope_rows * HEAD * 2;
    if (!span || rest - span != 2 * rope) return DECODER_BLOCK_FORMAT;

    b->has_first = find_encoding(table, encodings, "hidden_in", FIRST) != NULL;
    if (read_graph(table, encodings, STATEFUL, &b->graphs[STATEFUL]) ||
        (b->has_first && read_graph(table, encodings, FIRST, &b->graphs[FIRST])))
        return DECODER_BLOCK_FORMAT;
    const struct fixed_encoding *t = b->graphs[STATEFUL].t;
    // History is stored in the stateful k_out/v_out codes; every graph must agree with them.
    if (b->has_first && (!equal(t[T_k_out], b->graphs[FIRST].t[T_k_out]) ||
                         !equal(t[T_v_out], b->graphs[FIRST].t[T_v_out])))
        return DECODER_BLOCK_FORMAT;
    static const char *const stored[][2] = {{"k_out", "past_k"}, {"k_out", "k_cat"}, {"v_out", "past_v"},
                                            {"v_out", "v_cat"}, {"scaled_qk", "scaled_qk_nfc"},
                                            {"masked_qk", "masked_qk_ncf"}};
    for (size_t i = 0; i < sizeof stored / sizeof *stored; ++i) {
        struct fixed_encoding x, y;
        if (read_encoding(table, encodings, stored[i][0], STATEFUL, &x) ||
            read_encoding(table, encodings, stored[i][1], STATEFUL, &y) || !equal(x, y))
            return DECODER_BLOCK_FORMAT;
    }
    if (read_encoding(table, encodings, "masked_qk", STATEFUL, &b->masked_qk) ||
        read_encoding(table, encodings, "mask", STATEFUL, &b->mask) ||
        read_encoding(table, encodings, "k_kv8", STATEFUL, &b->k8) ||
        read_encoding(table, encodings, "v_kv8", STATEFUL, &b->v8) ||
        fabs(b->k8.scale / t[T_k_expand].scale - 256) >= 1e-4 ||
        fabs(b->v8.scale / t[T_v_expand].scale - 256) >= 1e-4)
        return DECODER_BLOCK_FORMAT;
    b->mask_code = (uint16_t)fixed_quantize(0.0f, b->mask, 65535);

    struct constant c;
#define CONSTANT(name, dtype, count) \
    if (find_constant(data, span, constants, name, dtype, count, &c)) return DECODER_BLOCK_FORMAT
    CONSTANT("rms1_gamma", 1, HIDDEN);
    real_values(&c, b->gamma1);
    CONSTANT("rms2_gamma", 1, HIDDEN);
    real_values(&c, b->gamma2);
    CONSTANT("rms1_bias_reshape", 3, HIDDEN);
    real_values(&c, b->norm_bias1);
    CONSTANT("rms2_bias_reshape", 3, HIDDEN);
    real_values(&c, b->norm_bias2);
    CONSTANT("rope_sign", 2, HEAD);
    real_values(&c, b->rope_sign);
    CONSTANT("attention_scale", 2, 1);
    real_values(&c, &b->attention_scale);
    CONSTANT("q_bias", 2, HIDDEN);
    b->bias_q = c.e;
    memcpy(b->q_bias, c.codes, sizeof b->q_bias);
    CONSTANT("k_bias", 2, KV);
    b->bias_k = c.e;
    memcpy(b->k_bias, c.codes, sizeof b->k_bias);
    CONSTANT("v_bias", 2, KV);
    b->bias_v = c.e;
    memcpy(b->v_bias, c.codes, sizeof b->v_bias);
    // o_in_zero is added to the attention output; the codes are carried over only because it is zero.
    CONSTANT("o_in_zero", 2, HIDDEN);
    for (size_t i = 0; i < HIDDEN; ++i) {
        uint16_t code;
        memcpy(&code, c.codes + 2 * i, 2);
        if (code + c.e.offset) return DECODER_BLOCK_FORMAT;
    }
#undef CONSTANT

    b->cos = malloc(rope);
    b->sin = malloc(rope);
    if (!b->cos || !b->sin) return DECODER_BLOCK_RESOURCE;
    memcpy(b->cos, data + span, rope);
    memcpy(b->sin, data + span + rope, rope);
    return DECODER_BLOCK_OK;
}

// The seven projections in image order: rows and input width.
static const unsigned shapes[7][2] = {{HIDDEN, HIDDEN}, {KV, HIDDEN}, {KV, HIDDEN}, {HIDDEN, HIDDEN},
                                      {FFN, HIDDEN}, {FFN, HIDDEN}, {HIDDEN, FFN}};
enum { W_q, W_k, W_v, W_o, W_gate, W_up, W_down };

static void project(struct fixed_block *b, int which, const uint16_t *x, struct fixed_encoding in,
                    struct fixed_encoding out, uint16_t *y) {
    FIXED_LAP(MIDDLE);
    fixed_project(b->projector, &b->w[which], x, in, out, y);
    FIXED_LAP(PROJECT);
}

// Splits the image into aligned per-projection arrays and checks every row.
static int load_weights(struct fixed_block *b, const uint8_t *image) {
    for (int i = 0; i < 7; ++i) {
        struct fixed_projection *w = &b->w[i];
        w->rows = shapes[i][0];
        w->width = shapes[i][1];
        const size_t size = w->rows * w->width;
        w->codes = memalign(128, size);
        w->scales = malloc(w->rows * sizeof *w->scales);
        w->row_sums = malloc(w->rows * sizeof *w->row_sums);
        if (!w->codes || !w->scales || !w->row_sums) return DECODER_BLOCK_RESOURCE;
        memcpy(w->codes, image, size);
        memcpy(w->scales, image + size, w->rows * sizeof *w->scales);
        image += size + w->rows * sizeof *w->scales;
        for (size_t n = 0; n < w->rows; ++n) {
            if (!isfinite(w->scales[n]) || w->scales[n] < 0) return DECODER_BLOCK_FORMAT;
            int32_t sum = 0;
            for (size_t k = 0; k < w->width; ++k) {
                const int8_t code = w->codes[n * w->width + k];
                if (code == -128 || (w->scales[n] == 0 && code)) return DECODER_BLOCK_FORMAT;
                sum += code;
            }
            w->row_sums[n] = sum;
        }
    }
    return DECODER_BLOCK_OK;
}

void fixed_block_destroy(struct fixed_block *b) {
    if (!b) return;
    free(b->v_narrow);
    free(b->k_narrow);
    free(b->values);
    free(b->keys);
    free(b->sin);
    free(b->cos);
    for (int i = 6; i >= 0; --i) {
        free(b->w[i].row_sums);
        free(b->w[i].scales);
        free(b->w[i].codes);
    }
    fixed_projector_destroy(b->projector);
    free(b);
}

int fixed_block_create(const void *weights, size_t weight_bytes, const void *profile, size_t profile_bytes,
                       struct fixed_block **out) {
    if (!out) return DECODER_BLOCK_ARGUMENT;
    *out = NULL;
    if (!weights || !profile || weight_bytes != DECODER_BLOCK_WEIGHT_BYTES) return DECODER_BLOCK_ARGUMENT;
    struct fixed_block *b = calloc(1, sizeof *b);
    if (!b) return DECODER_BLOCK_RESOURCE;
    int status = load_profile(b, profile, profile_bytes);
    if (!status) {
        const size_t rows = b->capacity;
        b->keys = malloc(rows * KV * sizeof *b->keys);
        b->values = malloc(rows * KV * sizeof *b->values);
        b->k_narrow = malloc(rows * KV);
        b->v_narrow = malloc(rows * KV);
        if (!b->keys || !b->values || !b->k_narrow || !b->v_narrow) {
            status = DECODER_BLOCK_RESOURCE;
        } else {
            status = load_weights(b, weights);
            if (!status) status = fixed_projector_create(&b->projector);
        }
    }
    if (status) {
        fixed_block_destroy(b);
        return status;
    }
    *out = b;
    return DECODER_BLOCK_OK;
}

int fixed_block_write_kv(struct fixed_block *b, unsigned rows, const uint16_t *k, const uint16_t *v) {
    if (!b || rows > b->capacity || (rows && (!k || !v))) return DECODER_BLOCK_ARGUMENT;
    if (rows) {
        memcpy(b->keys, k, (size_t)rows * KV * sizeof *k);
        memcpy(b->values, v, (size_t)rows * KV * sizeof *v);
    }
    b->length = rows;
    return DECODER_BLOCK_OK;
}

int fixed_block_truncate(struct fixed_block *b, unsigned length) {
    if (!b || length > b->length) return DECODER_BLOCK_ARGUMENT;
    b->length = length;
    return DECODER_BLOCK_OK;
}

unsigned fixed_block_length(const struct fixed_block *b) {
    return b->length;
}

void fixed_block_read_kv(const struct fixed_block *b, uint16_t *k, uint16_t *v) {
    memcpy(k, b->keys, (size_t)b->length * KV * sizeof *k);
    memcpy(v, b->values, (size_t)b->length * KV * sizeof *v);
}

// RoPE of `heads` heads: x * cos + [high half, low half of x] * sign * sin.
static void rope(struct fixed_block *b, const struct fixed_encoding *t, const uint16_t *x, size_t heads,
                 int signed_id, const float *cos, const float *sin, struct fixed_encoding in,
                 struct fixed_encoding out, uint16_t *y) {
    struct scratch *s = &b->s;
    const size_t n = heads * HEAD;
    const int by_cos = signed_id + 1, by_sin = signed_id + 2;  // Same order as TENSORS.
    for (size_t h = 0; h < heads; ++h) {
        memcpy(s->swap + h * HEAD, x + h * HEAD + HALF, HALF * sizeof *x);
        memcpy(s->swap + h * HEAD + HALF, x + h * HEAD, HALF * sizeof *x);
    }
    fixed_mul(s->swap, in, b->rope_sign, HEAD, n, t[signed_id], s->signed_);
    fixed_mul(x, in, cos, HEAD, n, t[by_cos], s->by_cos);
    fixed_mul(s->signed_, t[signed_id], sin, HEAD, n, t[by_sin], s->by_sin);
    fixed_add(s->by_cos, t[by_cos], s->by_sin, t[by_sin], n, n, out, y);
}

// Attention of one head over `len` rows; the narrow K/V of its group are already prepared.
static void attend(struct fixed_block *b, const struct fixed_encoding *t, int first, size_t head, size_t len) {
    struct scratch *s = &b->s;
    const size_t group = head / (HEADS / KV_HEADS);
    const uint8_t *k = b->k_narrow + group * len * HEAD, *v = b->v_narrow + group * len * HEAD;
    const uint16_t *q = s->q_rope + head * HEAD;
    const double score = b->k8.scale * t[T_q_rope].scale / t[T_qk].scale;
    for (size_t j = 0; j < len; ++j) {
        int64_t product = 0, sum = 0;
        for (size_t i = 0; i < HEAD; ++i) {
            const int32_t weight = k[j * HEAD + i] + b->k8.offset;
            product += (int64_t)weight * q[i];
            sum += weight;
        }
        s->qk[j] = fixed_product_code(product, sum, t[T_q_rope].offset, score, t[T_qk]);
    }
    fixed_mul(s->qk, t[T_qk], &b->attention_scale, 1, len, t[T_scaled_qk], s->scaled);
    struct fixed_encoding in = t[T_scaled_qk];
    const uint16_t *scores = s->scaled;
    if (!first) {
        fixed_add(s->scaled, in, &b->mask_code, b->mask, 1, len, b->masked_qk, s->masked);
        in = b->masked_qk;
        scores = s->masked;
    }
    FIXED_LAP(SCORE);
    fixed_softmax(scores, len, in, t[T_attention_probs], s->real, s->probabilities);
    FIXED_LAP(SOFTMAX);
    const double value = b->v8.scale * t[T_attention_probs].scale / t[T_av].scale;
    for (size_t i = 0; i < HEAD; ++i) {
        int64_t product = 0, sum = 0;
        for (size_t j = 0; j < len; ++j) {
            const int32_t weight = v[j * HEAD + i] + b->v8.offset;
            product += (int64_t)weight * s->probabilities[j];
            sum += weight;
        }
        s->av[head * HEAD + i] = fixed_product_code(product, sum, t[T_attention_probs].offset, value, t[T_av]);
    }
    FIXED_LAP(AV);
}

static void narrow_history(const uint16_t *rows, size_t length, const uint16_t *now, struct fixed_encoding in,
                           struct fixed_encoding out, uint8_t *narrow) {
    const size_t len = length + 1;
    for (size_t g = 0; g < KV_HEADS; ++g) {
        for (size_t j = 0; j < length; ++j)
            fixed_narrow(rows + j * KV + g * HEAD, HEAD, in, out, narrow + (g * len + j) * HEAD);
        fixed_narrow(now + g * HEAD, HEAD, in, out, narrow + (g * len + length) * HEAD);
    }
}

int fixed_block_run(struct fixed_block *b, unsigned expected, const float *hidden, uint16_t *output) {
    if (!b || !hidden || !output || expected != b->length || expected >= b->capacity || expected < b->rope_first ||
        expected - b->rope_first >= b->rope_rows || (!expected && !b->has_first))
        return DECODER_BLOCK_ARGUMENT;
    for (size_t i = 0; i < HIDDEN; ++i)
        if (!isfinite(hidden[i])) return DECODER_BLOCK_NONFINITE;
    struct scratch *s = &b->s;
    const int first = expected == 0;
    const struct fixed_encoding *t = b->graphs[first ? FIRST : STATEFUL].t;
    FIXED_START();

    for (size_t i = 0; i < HIDDEN; ++i) {
        // The input conversion is the one FP64 quantization: it defines the codes every later node reads.
        const double code = round((double)hidden[i] / t[T_hidden_in].scale - t[T_hidden_in].offset);
        s->hidden[i] = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
    }
    fixed_rmsnorm(s->hidden, t[T_hidden_in], b->gamma1, b->norm_bias1, HIDDEN, b->epsilon, t[T_rms1], s->rms);
    FIXED_LAP(PREP);
    project(b, W_q, s->rms, t[T_rms1], t[T_q_matmul_split], s->q_split);
    fixed_add(s->q_split, t[T_q_matmul_split], b->q_bias, b->bias_q, HIDDEN, HIDDEN, t[T_q], s->q);
    project(b, W_k, s->rms, t[T_rms1], t[T_k_matmul_split], s->k_split);
    fixed_add(s->k_split, t[T_k_matmul_split], b->k_bias, b->bias_k, KV, KV, t[T_k], s->k);
    project(b, W_v, s->rms, t[T_rms1], t[T_v_matmul_split], s->v_split);
    // v_out comes from the BiasAdd inputs, not from a quantized (and possibly saturated) v.
    fixed_add(s->v_split, t[T_v_matmul_split], b->v_bias, b->bias_v, KV, KV, t[T_v_out], s->v_out);

    float cos[HEAD], sin[HEAD];
    const size_t row = (size_t)(expected - b->rope_first) * HEAD;
    for (size_t i = 0; i < HEAD; ++i) {
        cos[i] = fixed_real(b->cos[row + i], t[T_cos]);
        sin[i] = fixed_real(b->sin[row + i], t[T_sin]);
    }
    rope(b, t, s->q, HEADS, T_q_rope_signed, cos, sin, t[T_q], t[T_q_rope], s->q_rope);
    rope(b, t, s->k, KV_HEADS, T_k_rope_signed, cos, sin, t[T_k], t[T_k_out], s->k_out);
    FIXED_LAP(BIAS_ROPE);

    narrow_history(b->keys, expected, s->k_out, t[T_k_expand], b->k8, b->k_narrow);
    narrow_history(b->values, expected, s->v_out, t[T_v_expand], b->v8, b->v_narrow);
    FIXED_LAP(NARROW);
    for (size_t h = 0; h < HEADS; ++h) attend(b, t, first, h, (size_t)expected + 1);

    project(b, W_o, s->av, t[T_o_in_2d], t[T_o], s->o);
    fixed_add(s->o, t[T_o], s->hidden, t[T_hidden_in], HIDDEN, HIDDEN, t[T_residual1], s->residual);
    fixed_rmsnorm(s->residual, t[T_residual1], b->gamma2, b->norm_bias2, HIDDEN, b->epsilon, t[T_rms2], s->rms);
    project(b, W_gate, s->rms, t[T_rms2], t[T_gate], s->gate);
    project(b, W_up, s->rms, t[T_rms2], t[T_up], s->up);
    FIXED_LAP(MIDDLE);
    fixed_sigmoid(s->gate, FFN, t[T_gate], t[T_gate_sigmoid], s->sigmoid);
    for (size_t i = 0; i < FFN; ++i) s->real[i] = fixed_real(s->sigmoid[i], t[T_gate_sigmoid]);
    fixed_mul(s->gate, t[T_gate], s->real, FFN, FFN, t[T_silu], s->silu);
    for (size_t i = 0; i < FFN; ++i) s->real[i] = fixed_real(s->up[i], t[T_up]);
    fixed_mul(s->silu, t[T_silu], s->real, FFN, FFN, t[T_silu_product], s->product);
    FIXED_LAP(SWIGLU);
    // `gate` is reused for the down output.
    project(b, W_down, s->product, t[T_silu_product], t[T_down], s->gate);
    fixed_add(s->gate, t[T_down], s->residual, t[T_residual1], HIDDEN, HIDDEN, t[T_hidden_out], s->out);

    memcpy(b->keys + (size_t)expected * KV, s->k_out, sizeof s->k_out);
    memcpy(b->values + (size_t)expected * KV, s->v_out, sizeof s->v_out);
    memcpy(output, s->out, sizeof s->out);
    b->length = expected + 1;
    FIXED_LAP(COMMIT);
    return DECODER_BLOCK_OK;
}
