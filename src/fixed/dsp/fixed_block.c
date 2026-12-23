// RMSNorm, q/k/v, RoPE, attention, o, residual, RMSNorm, SwiGLU, down, residual, in the QNN node order.
#include "fixed_block.h"
#include "fixed_attention.h"
#include "fixed_kernels.h"
#include "fixed_profile.h"
#include "fixed_project.h"
#ifdef DECODER_BLOCK_FIXED_T512
#include "fixed_prefill.h"
#endif
#ifdef DECODER_BLOCK_FIXED_HMX_PROJ
#include "fixed_prefill_hmx.h"
#endif
#include "decoder_block.h"
#ifndef __hexagon__
#include <malloc.h>  // memalign; the Hexagon library declares it in stdlib.h.
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(DECODER_BLOCK_FIXED_T512_COMMIT_OPT) && defined(__HVX__)
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

enum {
    HIDDEN = DECODER_BLOCK_HIDDEN, KV = DECODER_BLOCK_KV, FFN = DECODER_BLOCK_FFN, HEAD = DECODER_BLOCK_HEAD,
    HEADS = HIDDEN / HEAD, KV_HEADS = KV / HEAD, HALF = HEAD / 2,
    STATEFUL = 0, FIRST = 1, PREFILL = 2, GRAPHS = 3,
    HEADER_BYTES = 40, ENCODING_BYTES = 48, CONSTANT_BYTES = 56,
};

#define TENSORS(X) \
    X(hidden_in) X(rms1) X(q_matmul_split) X(q) X(k_matmul_split) X(k) X(v_matmul_split) X(v) X(q_heads) X(k_heads) \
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
    uint16_t av[HIDDEN], o[HIDDEN], residual[HIDDEN], gate[FFN], up[FFN], product[FFN];
    uint16_t out[HIDDEN];
};

enum fixed_block_lifecycle {
    FIXED_BLOCK_BUILDING = 1,
    FIXED_BLOCK_READY = 2,
    FIXED_BLOCK_CLEANUP_PENDING = 3,
};

struct fixed_block {
    unsigned capacity, rope_first, rope_rows, length;
    enum fixed_block_lifecycle lifecycle;
    double epsilon;
    int has_first, has_prefill;
    struct graph graphs[GRAPHS];
    struct fixed_encoding masked_qk, mask, k8, v8;  // masked_qk and mask exist only with history.
    struct fixed_encoding bias_q, bias_k, bias_v;
#ifdef DECODER_BLOCK_FIXED_SOFTMAX_LUT
    uint16_t *softmax_exp_table[GRAPHS];
#endif
#ifdef DECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT
    uint16_t *scale_mask_table[GRAPHS];
#endif
    uint16_t q_bias[HIDDEN], k_bias[KV], v_bias[KV], rope_sign_codes[HEAD], mask_code;
    double gamma1[HIDDEN], gamma2[HIDDEN], norm_bias1[HIDDEN], norm_bias2[HIDDEN];
    float rope_sign[HEAD], attention_scale;
    struct fixed_encoding rope_sign_encoding;
    struct fixed_projection w[7];
#ifdef DECODER_BLOCK_FIXED_PROJ_MULTIPLIER_CACHE
    double *projection_multipliers[2][7];
#endif
    struct fixed_projector *projector;
    uint16_t *cos, *sin, *keys, *values;
    uint16_t *silu[GRAPHS];      // Gate code to silu code.
    uint8_t *k8_rows, *v8_rows;  // Converted history, [kv_head][capacity][head_dim].
    int32_t *k_sums;             // [kv_head][capacity]
#ifdef DECODER_BLOCK_FIXED_T512
    struct fixed_prefill *prefill;
    uint16_t *prefill_hidden, *prefill_keys, *prefill_values;
    struct fixed_encoding attention_scale_encoding;
    uint16_t attention_scale_code;
#endif
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
    uint16_t *next_dump;
    int next_dump_ready;
#endif
    struct scratch s;
};

static uint32_t get32(const uint8_t *p) {
    uint32_t value;
    memcpy(&value, p, 4);
    return value;
}

static int size_bytes(size_t count, size_t item, size_t *bytes) {
    if (!bytes || (count && item > SIZE_MAX / count)) return -1;
    *bytes = count * item;
    return 0;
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

static void real_values_exact(const struct constant *c, double *out) {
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
        out[i] = ((double)code + c->e.offset) * c->e.scale;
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
    b->epsilon = epsilon;
    if ((b->capacity != 512 && b->capacity != DECODER_BLOCK_CAPACITY) || !b->rope_rows ||
        b->rope_rows > b->capacity || b->rope_first > b->capacity - b->rope_rows || !(b->epsilon > 0) ||
        encodings > 256 || constants > 32 || (bytes - HEADER_BYTES) / ENCODING_BYTES < encodings)
        return DECODER_BLOCK_FORMAT;
    const uint8_t *table = p + HEADER_BYTES, *data = table + (size_t)encodings * ENCODING_BYTES;
    const size_t rest = bytes - (size_t)(data - p), span = constant_span(data, rest, constants);
    const size_t rope = (size_t)b->rope_rows * HEAD * 2;
    if (!span || rest - span != 2 * rope) return DECODER_BLOCK_FORMAT;

    int seen[GRAPHS] = {0};
    for (uint32_t i = 0; i < encodings; ++i) {
        const uint32_t graph = get32(table + (size_t)i * ENCODING_BYTES + 44);
        if (graph >= GRAPHS) return DECODER_BLOCK_FORMAT;
        seen[graph] = 1;
    }
    b->has_first = seen[FIRST];
    b->has_prefill = seen[PREFILL];
    if (b->has_first && b->has_prefill) return DECODER_BLOCK_FORMAT;
#ifndef DECODER_BLOCK_FIXED_T512
    if (b->has_prefill) return DECODER_BLOCK_FORMAT;
#else
    if (b->has_prefill && (b->capacity != DECODER_BLOCK_CAPACITY || b->rope_first != 0 || b->rope_rows != 513))
        return DECODER_BLOCK_FORMAT;
#endif
    if (read_graph(table, encodings, STATEFUL, &b->graphs[STATEFUL]) ||
        (b->has_first && read_graph(table, encodings, FIRST, &b->graphs[FIRST])) ||
        (b->has_prefill && read_graph(table, encodings, PREFILL, &b->graphs[PREFILL])))
        return DECODER_BLOCK_FORMAT;
    const struct fixed_encoding *t = b->graphs[STATEFUL].t;
    // History is stored in the stateful k_out/v_out codes; every graph must agree with them.
    if (b->has_first && (!equal(t[T_k_out], b->graphs[FIRST].t[T_k_out]) ||
                         !equal(t[T_v_out], b->graphs[FIRST].t[T_v_out])))
        return DECODER_BLOCK_FORMAT;
    if (b->has_prefill && (!equal(t[T_k_out], b->graphs[PREFILL].t[T_k_out]) ||
                           !equal(t[T_v_out], b->graphs[PREFILL].t[T_v_out])))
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
#ifdef DECODER_BLOCK_FIXED_T512
    if (b->has_prefill) {
        struct fixed_encoding pk8, pv8;
        if (read_encoding(table, encodings, "k_kv8", PREFILL, &pk8) ||
            read_encoding(table, encodings, "v_kv8", PREFILL, &pv8) || !equal(pk8, b->k8) || !equal(pv8, b->v8))
            return DECODER_BLOCK_FORMAT;
    }
#endif
    b->mask_code = (uint16_t)fixed_quantize(0.0f, b->mask, 65535);

    struct constant c;
#define CONSTANT(name, dtype, count) \
    if (find_constant(data, span, constants, name, dtype, count, &c)) return DECODER_BLOCK_FORMAT
    CONSTANT("rms1_gamma", 1, HIDDEN);
    real_values_exact(&c, b->gamma1);
    CONSTANT("rms2_gamma", 1, HIDDEN);
    real_values_exact(&c, b->gamma2);
    CONSTANT("rms1_bias_reshape", 3, HIDDEN);
    real_values_exact(&c, b->norm_bias1);
    CONSTANT("rms2_bias_reshape", 3, HIDDEN);
    real_values_exact(&c, b->norm_bias2);
    CONSTANT("rope_sign", 2, HEAD);
    b->rope_sign_encoding = c.e;
    memcpy(b->rope_sign_codes, c.codes, sizeof b->rope_sign_codes);
    real_values(&c, b->rope_sign);
    CONSTANT("attention_scale", 2, 1);
    real_values(&c, &b->attention_scale);
#ifdef DECODER_BLOCK_FIXED_T512
    b->attention_scale_encoding = c.e;
    memcpy(&b->attention_scale_code, c.codes, sizeof(b->attention_scale_code));
#endif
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

#ifdef DECODER_BLOCK_FIXED_PROJ_MULTIPLIER_CACHE
static struct fixed_projection projection_for(struct fixed_block *b, int which, int first) {
    struct fixed_projection weight = b->w[which];
    weight.multipliers = b->projection_multipliers[first ? FIRST : STATEFUL][which];
    return weight;
}
#endif

static int project(struct fixed_block *b, int which, int first, const uint16_t *x, struct fixed_encoding in,
                   struct fixed_encoding out, uint16_t *y) {
    FIXED_LAP(MIDDLE);
#ifdef DECODER_BLOCK_FIXED_PROJ_MULTIPLIER_CACHE
    const struct fixed_projection weight = projection_for(b, which, first);
    const int status = fixed_project(b->projector, &weight, x, in, out, y);
#else
    (void)first;
    const int status = fixed_project(b->projector, &b->w[which], x, in, out, y);
#endif
    FIXED_LAP(PROJECT);
    return status;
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

#ifdef DECODER_BLOCK_FIXED_PROJ_MULTIPLIER_CACHE
static int build_projection_multiplier_cache(struct fixed_block *b) {
    static const unsigned input_tensor[7] = {
        T_rms1, T_rms1, T_rms1, T_o_in_2d, T_rms2, T_rms2, T_silu_product,
    };
    static const unsigned output_tensor[7] = {
        T_q_matmul_split, T_k_matmul_split, T_v_matmul_split, T_o, T_gate, T_up, T_down,
    };
    for (int graph = STATEFUL; graph <= FIRST; ++graph) {
        if (graph == FIRST && !b->has_first) continue;
        const struct fixed_encoding *t = b->graphs[graph].t;
        for (int i = 0; i < 7; ++i) {
            size_t bytes;
            if (size_bytes(b->w[i].rows, sizeof(double), &bytes)) return DECODER_BLOCK_RESOURCE;
            b->projection_multipliers[graph][i] = memalign(128, bytes);
            if (!b->projection_multipliers[graph][i]) return DECODER_BLOCK_RESOURCE;
            fixed_project_build_multiplier_cache(b->w[i].scales, b->w[i].rows,
                                                 t[input_tensor[i]].scale, t[output_tensor[i]].scale,
                                                 b->projection_multipliers[graph][i]);
        }
    }
    return DECODER_BLOCK_OK;
}
#endif

int fixed_block_busy(const struct fixed_block *b) {
    if (!b) return 0;
    if (fixed_projector_busy(b->projector)) return 1;
#ifdef DECODER_BLOCK_FIXED_T512
    if (fixed_prefill_busy(b->prefill)) return 1;
#endif
    return 0;
}

int fixed_block_cleanup_pending(const struct fixed_block *b) {
    return b && b->lifecycle == FIXED_BLOCK_CLEANUP_PENDING;
}

size_t fixed_block_vtcm_bytes(const struct fixed_block *b) {
#ifdef DECODER_BLOCK_FIXED_T512
    return b && b->prefill ? fixed_prefill_vtcm_bytes(b->prefill) : 0;
#else
    (void)b;
    return 0;
#endif
}

int fixed_block_destroy(struct fixed_block *b) {
    if (!b) return 0;
    b->lifecycle = FIXED_BLOCK_CLEANUP_PENDING;
    if (fixed_block_busy(b)) return -1;
#ifdef DECODER_BLOCK_FIXED_T512
    if (fixed_prefill_destroy(b->prefill)) return -1;
    b->prefill = NULL;
#endif
    if (fixed_projector_destroy(b->projector)) return -1;
    b->projector = NULL;
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
    free(b->next_dump);
#endif
#ifdef DECODER_BLOCK_FIXED_T512
    free(b->prefill_values);
    free(b->prefill_keys);
    free(b->prefill_hidden);
#endif
    for (int g = GRAPHS - 1; g >= 0; --g) free(b->silu[g]);
    free(b->k_sums);
    free(b->v8_rows);
    free(b->k8_rows);
    free(b->values);
    free(b->keys);
    free(b->sin);
    free(b->cos);
#ifdef DECODER_BLOCK_FIXED_PROJ_MULTIPLIER_CACHE
    for (int graph = FIRST; graph >= STATEFUL; --graph)
        for (int i = 6; i >= 0; --i) {
            free(b->projection_multipliers[graph][i]);
        }
#endif
    for (int i = 6; i >= 0; --i) {
        free(b->w[i].row_sums);
        free(b->w[i].scales);
        free(b->w[i].codes);
    }
#ifdef DECODER_BLOCK_FIXED_SOFTMAX_LUT
    for (int g = GRAPHS - 1; g >= 0; --g) free(b->softmax_exp_table[g]);
#endif
#ifdef DECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT
    for (int g = GRAPHS - 1; g >= 0; --g) free(b->scale_mask_table[g]);
#endif
    free(b);
    return 0;
}

static int build_tables(struct fixed_block *b) {
    for (int g = 0; g < GRAPHS; ++g) {
        if ((g == FIRST && !b->has_first) || (g == PREFILL && !b->has_prefill)) continue;
        const struct fixed_encoding *t = b->graphs[g].t;
        b->silu[g] = malloc(65536 * sizeof **b->silu);
        if (!b->silu[g]) return DECODER_BLOCK_RESOURCE;
        fixed_silu_table(t[T_gate], t[T_gate_sigmoid], t[T_silu], b->silu[g]);
    }
    return DECODER_BLOCK_OK;
}

#ifdef DECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT
static int build_decode_attention_tables(struct fixed_block *b) {
    const int graphs[] = {STATEFUL, FIRST};
    for (size_t i = 0; i < sizeof graphs / sizeof *graphs; ++i) {
        const int graph = graphs[i];
        if (graph == FIRST && !b->has_first) continue;
        const struct fixed_encoding *t = b->graphs[graph].t;
        b->scale_mask_table[graph] = malloc(65536 * sizeof(*b->scale_mask_table[graph]));
        if (!b->scale_mask_table[graph]) return DECODER_BLOCK_RESOURCE;
        if (fixed_decode_attention_score_table(b->attention_scale, t[T_qk], t[T_scaled_qk], b->mask_code, b->mask,
                                               b->masked_qk, graph == STATEFUL,
                                               b->scale_mask_table[graph]))
            return DECODER_BLOCK_FORMAT;
    }
    return DECODER_BLOCK_OK;
}
#endif

#ifdef DECODER_BLOCK_FIXED_SOFTMAX_LUT
static int build_decode_softmax_tables(struct fixed_block *b) {
    const int graphs[] = {STATEFUL, FIRST};
    for (size_t i = 0; i < sizeof graphs / sizeof *graphs; ++i) {
        const int graph = graphs[i];
        if (graph == FIRST && !b->has_first) continue;
        const float scale = (float)(graph == FIRST ? b->graphs[FIRST].t[T_scaled_qk].scale
                                                   : b->masked_qk.scale);
        b->softmax_exp_table[graph] = malloc(65536 * sizeof(*b->softmax_exp_table[graph]));
        if (!b->softmax_exp_table[graph]) return DECODER_BLOCK_RESOURCE;
        if (fixed_decode_softmax_exp_table(scale, b->softmax_exp_table[graph]))
            return DECODER_BLOCK_FORMAT;
    }
    return DECODER_BLOCK_OK;
}
#endif

#ifdef DECODER_BLOCK_FIXED_T512
static int prefill_encoding(const uint8_t *table, uint32_t count, const char *name, struct fixed_encoding *out) {
    return read_encoding(table, count, name, PREFILL, out);
}

static int create_prefill(struct fixed_block *b, const uint8_t *table, uint32_t encodings) {
    if (!b->has_prefill) return DECODER_BLOCK_OK;
    static const int map[FIXED_PREFILL_TENSOR_COUNT] = {
        [FIXED_PREFILL_HIDDEN_IN] = T_hidden_in, [FIXED_PREFILL_RMS1] = T_rms1,
        [FIXED_PREFILL_Q_MATMUL_SPLIT] = T_q_matmul_split, [FIXED_PREFILL_Q_CODE] = T_q,
        [FIXED_PREFILL_K_MATMUL_SPLIT] = T_k_matmul_split, [FIXED_PREFILL_K_CODE] = T_k,
        [FIXED_PREFILL_V_MATMUL_SPLIT] = T_v_matmul_split, [FIXED_PREFILL_V_CODE] = T_v,
        [FIXED_PREFILL_V_OUT] = T_v_out,
        [FIXED_PREFILL_Q_ROPE_SWAP] = T_q_rope_swap, [FIXED_PREFILL_Q_ROPE_SIGNED] = T_q_rope_signed,
        [FIXED_PREFILL_Q_ROPE_COS] = T_q_rope_cos, [FIXED_PREFILL_Q_ROPE_SIN] = T_q_rope_sin,
        [FIXED_PREFILL_Q_ROPE] = T_q_rope, [FIXED_PREFILL_K_ROPE_SWAP] = T_k_rope_swap,
        [FIXED_PREFILL_K_ROPE_SIGNED] = T_k_rope_signed, [FIXED_PREFILL_K_ROPE_COS] = T_k_rope_cos,
        [FIXED_PREFILL_K_ROPE_SIN] = T_k_rope_sin, [FIXED_PREFILL_K_OUT] = T_k_out,
        [FIXED_PREFILL_QK] = T_qk, [FIXED_PREFILL_SCALED_QK] = T_scaled_qk,
        [FIXED_PREFILL_ATTENTION_PROBS] = T_attention_probs,
        [FIXED_PREFILL_AV] = T_av, [FIXED_PREFILL_O_IN_2D] = T_o_in_2d,
        [FIXED_PREFILL_O_CODE] = T_o, [FIXED_PREFILL_RESIDUAL1] = T_residual1,
        [FIXED_PREFILL_RMS2] = T_rms2, [FIXED_PREFILL_GATE_CODE] = T_gate,
        [FIXED_PREFILL_UP_CODE] = T_up, [FIXED_PREFILL_GATE_SIGMOID] = T_gate_sigmoid,
        [FIXED_PREFILL_SILU] = T_silu, [FIXED_PREFILL_SILU_PRODUCT] = T_silu_product,
        [FIXED_PREFILL_DOWN_CODE] = T_down, [FIXED_PREFILL_HIDDEN_OUT] = T_hidden_out,
        [FIXED_PREFILL_COS] = T_cos, [FIXED_PREFILL_SIN] = T_sin,
    };
    struct fixed_prefill_config c;
    memset(&c, 0, sizeof(c));
    c.weights = b->w; c.gamma1 = b->gamma1; c.gamma2 = b->gamma2; c.bias1 = b->norm_bias1; c.bias2 = b->norm_bias2;
    c.rope_sign = b->rope_sign; c.q_bias = b->q_bias; c.k_bias = b->k_bias; c.v_bias = b->v_bias;
    c.cos = b->cos; c.sin = b->sin; c.q_bias_encoding = b->bias_q; c.k_bias_encoding = b->bias_k;
    c.v_bias_encoding = b->bias_v; c.k8 = b->k8; c.v8 = b->v8; c.epsilon = b->epsilon;
    c.attention_scale_code = b->attention_scale_code;
    for (int i = 0; i < FIXED_PREFILL_TENSOR_COUNT; ++i) {
        if (i == FIXED_PREFILL_ATTENTION_SCALE) c.tensor[i] = b->attention_scale_encoding;
        else if (i == FIXED_PREFILL_SCALED_QK_NFC) {
            if (prefill_encoding(table, encodings, "scaled_qk_nfc", &c.tensor[i])) return DECODER_BLOCK_FORMAT;
        } else if (i == FIXED_PREFILL_MASK) {
            if (prefill_encoding(table, encodings, "mask", &c.tensor[i])) return DECODER_BLOCK_FORMAT;
        } else if (i == FIXED_PREFILL_MASK_NFC) {
            if (prefill_encoding(table, encodings, "mask_nfc", &c.tensor[i])) return DECODER_BLOCK_FORMAT;
        } else if (i == FIXED_PREFILL_MASKED_QK) {
            if (prefill_encoding(table, encodings, "masked_qk", &c.tensor[i])) return DECODER_BLOCK_FORMAT;
        } else if (i == FIXED_PREFILL_MASKED_QK_NCF) {
            if (prefill_encoding(table, encodings, "masked_qk_ncf", &c.tensor[i])) return DECODER_BLOCK_FORMAT;
        } else c.tensor[i] = b->graphs[PREFILL].t[map[i]];
    }
    const size_t hidden_count = (size_t)DECODER_BLOCK_BATCH * HIDDEN;
    const size_t kv_count = (size_t)DECODER_BLOCK_BATCH * KV;
    size_t hidden_bytes, kv_bytes;
    if (size_bytes(hidden_count, sizeof(*b->prefill_hidden), &hidden_bytes) ||
        size_bytes(kv_count, sizeof(*b->prefill_keys), &kv_bytes)) return DECODER_BLOCK_RESOURCE;
    b->prefill_hidden = memalign(128, hidden_bytes);
    b->prefill_keys = memalign(128, kv_bytes);
    b->prefill_values = memalign(128, kv_bytes);
    if (!b->prefill_hidden || !b->prefill_keys || !b->prefill_values) return DECODER_BLOCK_RESOURCE;
    return fixed_prefill_create(&c, &b->prefill);
}
#endif

int fixed_block_create(const void *weights, size_t weight_bytes, const void *profile, size_t profile_bytes,
                       struct fixed_block **out) {
    if (!out) return DECODER_BLOCK_ARGUMENT;
    *out = NULL;
    if (!weights || !profile || weight_bytes != DECODER_BLOCK_WEIGHT_BYTES) return DECODER_BLOCK_ARGUMENT;
    struct fixed_block *b = calloc(1, sizeof *b);
    if (!b) return DECODER_BLOCK_RESOURCE;
    b->lifecycle = FIXED_BLOCK_BUILDING;
    int status = load_profile(b, profile, profile_bytes);
#ifdef DECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT
    if (!status) status = build_decode_attention_tables(b);
#endif
#ifdef DECODER_BLOCK_FIXED_SOFTMAX_LUT
    if (!status) status = build_decode_softmax_tables(b);
#endif
    if (!status) {
        const size_t rows = b->capacity;
        size_t kv_codes, kv_bytes, sum_codes, sum_bytes;
        if (size_bytes(rows, KV, &kv_codes) || size_bytes(kv_codes, sizeof(*b->keys), &kv_bytes) ||
            size_bytes(rows, KV_HEADS, &sum_codes) || size_bytes(sum_codes, sizeof(*b->k_sums), &sum_bytes)) {
            status = DECODER_BLOCK_RESOURCE;
        }
        if (!status) {
            b->keys = calloc(1, kv_bytes);
            b->values = calloc(1, kv_bytes);
            b->k8_rows = memalign(128, kv_codes);
            b->v8_rows = memalign(128, kv_codes);
            b->k_sums = calloc(1, sum_bytes);
        }
        if (!b->keys || !b->values || !b->k8_rows || !b->v8_rows || !b->k_sums) {
            status = DECODER_BLOCK_RESOURCE;
        } else {
            memset(b->k8_rows, 0, kv_codes);
            memset(b->v8_rows, 0, kv_codes);
            status = load_weights(b, weights);
#ifdef DECODER_BLOCK_FIXED_PROJ_MULTIPLIER_CACHE
            if (!status) status = build_projection_multiplier_cache(b);
#endif
            if (!status) status = build_tables(b);
            if (!status) status = fixed_projector_create(&b->projector);
#ifdef DECODER_BLOCK_FIXED_HMX_PROJ
            if (!status) status = fixed_projector_enable_hmx(b->projector, b->w);
#endif
#ifdef DECODER_BLOCK_FIXED_T512
            if (!status) {
                const uint32_t encodings = get32((const uint8_t *)profile + 20);
                const uint8_t *table = (const uint8_t *)profile + HEADER_BYTES;
                status = create_prefill(b, table, encodings);
            }
#endif
        }
    }
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
    if (!status) {
        b->next_dump = memalign(128, (size_t)FIXED_NEXT_DUMP_CODES * sizeof(*b->next_dump));
        if (!b->next_dump) status = DECODER_BLOCK_RESOURCE;
    }
#endif
    if (status) {
        int child_pending = 0;
#ifdef DECODER_BLOCK_FIXED_T512
        if (b->prefill && fixed_prefill_cleanup_pending(b->prefill)) child_pending = 1;
#endif
        if (b->projector && fixed_projector_cleanup_pending(b->projector)) child_pending = 1;
        if (child_pending || fixed_block_destroy(b)) {
#ifndef FIXED_BLOCK_MUTATION_DROP_FAILED_CREATE_OWNER
            b->lifecycle = FIXED_BLOCK_CLEANUP_PENDING;
            *out = b;
#endif
        }
        return status;
    }
    b->lifecycle = FIXED_BLOCK_READY;
    *out = b;
    return DECODER_BLOCK_OK;
}

// Converts one stored row into the attention buffers. Every graph reads it in the stateful K/V encodings.
static void convert_row(struct fixed_block *b, size_t row, const uint16_t *k, const uint16_t *v) {
    const struct fixed_encoding *t = b->graphs[STATEFUL].t;
    for (size_t g = 0; g < KV_HEADS; ++g) {
        const size_t at = (g * b->capacity + row) * HEAD;
        fixed_narrow(k + g * HEAD, HEAD, t[T_k_expand], b->k8, b->k8_rows + at);
        fixed_narrow(v + g * HEAD, HEAD, t[T_v_expand], b->v8, b->v8_rows + at);
        int32_t sum = 0;
        for (size_t i = 0; i < HEAD; ++i) sum += b->k8_rows[at + i];
        b->k_sums[g * b->capacity + row] = sum;
    }
}

int fixed_block_write_kv(struct fixed_block *b, unsigned rows, const uint16_t *k, const uint16_t *v) {
    if (!b || b->lifecycle != FIXED_BLOCK_READY || rows > b->capacity || (rows && (!k || !v)))
        return DECODER_BLOCK_ARGUMENT;
    if (rows) {
        memcpy(b->keys, k, (size_t)rows * KV * sizeof *k);
        memcpy(b->values, v, (size_t)rows * KV * sizeof *v);
        for (unsigned row = 0; row < rows; ++row) convert_row(b, row, k + (size_t)row * KV, v + (size_t)row * KV);
    }
    b->length = rows;
    return DECODER_BLOCK_OK;
}

int fixed_block_truncate(struct fixed_block *b, unsigned length) {
    if (!b || b->lifecycle != FIXED_BLOCK_READY || length > b->length) return DECODER_BLOCK_ARGUMENT;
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
static inline void rope_mul_codes(const uint16_t *a, struct fixed_encoding ea, const uint16_t *b,
                                  struct fixed_encoding eb, size_t n, struct fixed_encoding out, uint16_t *y) {
#ifdef DECODER_BLOCK_FIXED_ROPE_MUL_CACHE
    fixed_mul_codes_head_reuse(a, ea, b, eb, n, out, y);
#else
    fixed_mul_codes(a, ea, b, eb, HEAD, n, out, y);
#endif
}

static void rope(struct fixed_block *b, const struct fixed_encoding *t, const uint16_t *x, size_t heads,
                 int signed_id, const uint16_t *cos, const uint16_t *sin, struct fixed_encoding in,
                 struct fixed_encoding out, uint16_t *y) {
    struct scratch *s = &b->s;
    const size_t n = heads * HEAD;
    const int by_cos = signed_id + 1, by_sin = signed_id + 2;  // Same order as TENSORS.
    FIXED_MEASURE_START(rope_swap_mark);
    for (size_t h = 0; h < heads; ++h) {
        memcpy(s->swap + h * HEAD, x + h * HEAD + HALF, HALF * sizeof *x);
        memcpy(s->swap + h * HEAD + HALF, x + h * HEAD, HALF * sizeof *x);
    }
    FIXED_MEASURE_END(ROPE_SWAP_WORK, rope_swap_mark);
    FIXED_MEASURE_START(rope_sign_mark);
    rope_mul_codes(s->swap, in, b->rope_sign_codes, b->rope_sign_encoding, n, t[signed_id], s->signed_);
    FIXED_MEASURE_END(ROPE_SIGN_MUL_WORK, rope_sign_mark);
    FIXED_MEASURE_START(rope_cos_mark);
    rope_mul_codes(x, in, cos, t[T_cos], n, t[by_cos], s->by_cos);
    FIXED_MEASURE_END(ROPE_COS_MUL_WORK, rope_cos_mark);
    FIXED_MEASURE_START(rope_sin_mark);
    rope_mul_codes(s->signed_, t[signed_id], sin, t[T_sin], n, t[by_sin], s->by_sin);
    FIXED_MEASURE_END(ROPE_SIN_MUL_WORK, rope_sin_mark);
    FIXED_MEASURE_START(rope_add_mark);
    fixed_add(s->by_cos, t[by_cos], s->by_sin, t[by_sin], n, n, out, y);
    FIXED_MEASURE_END(ROPE_ADD_WORK, rope_add_mark);
}

static int run_one(struct fixed_block *b, unsigned expected, const float *hidden, uint16_t *output) {
    if (!b || !hidden || !output || expected != b->length || expected >= b->capacity || expected < b->rope_first ||
        expected - b->rope_first >= b->rope_rows || (!expected && !b->has_first)
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
        || expected != DECODER_BLOCK_BATCH
#endif
        )
        return DECODER_BLOCK_ARGUMENT;
#ifdef DECODER_BLOCK_FIXED_T512
    // R11-P1-02: Explicit T1 policy on a faulted session — reject compute before touching workspace.
    if (b->prefill && fixed_prefill_faulted(b->prefill)) return DECODER_BLOCK_ENGINE_FAULT;
#endif
    for (size_t i = 0; i < HIDDEN; ++i)
        if (!isfinite(hidden[i])) return DECODER_BLOCK_NONFINITE;
    struct scratch *s = &b->s;
    const int first = expected == 0;
    const struct fixed_encoding *t = b->graphs[first ? FIRST : STATEFUL].t;
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
    uint8_t saved_k8[KV], saved_v8[KV];
    int32_t saved_sums[KV_HEADS];
    int converted = 0;
    b->next_dump_ready = 0;
#define RESTORE_CURRENT_ROW() do { \
    if (converted) { \
        for (size_t g_ = 0; g_ < KV_HEADS; ++g_) { \
            const size_t at_ = (g_ * b->capacity + expected) * HEAD; \
            memcpy(b->k8_rows + at_, saved_k8 + g_ * HEAD, HEAD); \
            memcpy(b->v8_rows + at_, saved_v8 + g_ * HEAD, HEAD); \
            b->k_sums[g_ * b->capacity + expected] = saved_sums[g_]; \
        } \
    } \
} while (0)
#define NEXT_DUMP(id_, source_, count_) do { \
    if (DECODER_BLOCK_FIXED_NEXT_DUMP == (id_)) { \
        memcpy(b->next_dump, (source_), (size_t)(count_) * sizeof(*b->next_dump)); \
        RESTORE_CURRENT_ROW(); \
        b->next_dump_ready = 1; \
        return DECODER_BLOCK_DIAGNOSTIC_STOP; \
    } \
} while (0)
#define NEXT_DUMP_READY(id_) do { \
    if (DECODER_BLOCK_FIXED_NEXT_DUMP == (id_)) { \
        RESTORE_CURRENT_ROW(); \
        b->next_dump_ready = 1; \
        return DECODER_BLOCK_DIAGNOSTIC_STOP; \
    } \
} while (0)
#else
#define NEXT_DUMP(id_, source_, count_) do { (void)(source_); } while (0)
#define NEXT_DUMP_READY(id_) do { } while (0)
#endif
    FIXED_START();

    if (fixed_encode_host_input(hidden, HIDDEN, t[T_hidden_in], s->hidden)) return DECODER_BLOCK_FORMAT;
    if (fixed_rmsnorm(s->hidden, t[T_hidden_in], b->gamma1, b->norm_bias1,
                      HIDDEN, b->epsilon, t[T_rms1], s->rms)) return DECODER_BLOCK_FORMAT;
    NEXT_DUMP(FIXED_T512_DUMP_RMS1, s->rms, HIDDEN);
    FIXED_LAP(PREP);
    if (project(b, W_q, first, s->rms, t[T_rms1], t[T_q_matmul_split], s->q_split))
        return DECODER_BLOCK_RESOURCE;
    FIXED_MEASURE_START(q_bias_mark);
    fixed_add(s->q_split, t[T_q_matmul_split], b->q_bias, b->bias_q, HIDDEN, HIDDEN, t[T_q], s->q);
    FIXED_MEASURE_END(QKV_BIAS_WORK, q_bias_mark);
    NEXT_DUMP(FIXED_T512_DUMP_Q, s->q, HIDDEN);
    if (project(b, W_k, first, s->rms, t[T_rms1], t[T_k_matmul_split], s->k_split))
        return DECODER_BLOCK_RESOURCE;
    FIXED_MEASURE_START(k_bias_mark);
    fixed_add(s->k_split, t[T_k_matmul_split], b->k_bias, b->bias_k, KV, KV, t[T_k], s->k);
    FIXED_MEASURE_END(QKV_BIAS_WORK, k_bias_mark);
    NEXT_DUMP(FIXED_T512_DUMP_K, s->k, KV);
    if (project(b, W_v, first, s->rms, t[T_rms1], t[T_v_matmul_split], s->v_split))
        return DECODER_BLOCK_RESOURCE;
#if defined(DECODER_BLOCK_FIXED_NEXT_DUMP) && DECODER_BLOCK_FIXED_NEXT_DUMP == FIXED_T512_DUMP_V
    fixed_add(s->v_split, t[T_v_matmul_split], b->v_bias, b->bias_v, KV, KV, t[T_v], b->next_dump);
    b->next_dump_ready = 1;
    return DECODER_BLOCK_DIAGNOSTIC_STOP;
#endif
    // v_out comes from the BiasAdd inputs, not from a quantized (and possibly saturated) v.
    FIXED_MEASURE_START(v_bias_mark);
    fixed_add(s->v_split, t[T_v_matmul_split], b->v_bias, b->bias_v, KV, KV, t[T_v_out], s->v_out);
    FIXED_MEASURE_END(QKV_BIAS_WORK, v_bias_mark);

    const size_t row = (size_t)(expected - b->rope_first) * HEAD;
    FIXED_MEASURE_START(q_rope_mark);
    rope(b, t, s->q, HEADS, T_q_rope_signed, b->cos + row, b->sin + row,
         t[T_q], t[T_q_rope], s->q_rope);
    FIXED_MEASURE_END(ROPE_WORK, q_rope_mark);
    NEXT_DUMP(FIXED_T512_DUMP_Q_ROPE, s->q_rope, HIDDEN);
    FIXED_MEASURE_START(k_rope_mark);
    rope(b, t, s->k, KV_HEADS, T_k_rope_signed, b->cos + row, b->sin + row,
         t[T_k], t[T_k_out], s->k_out);
    FIXED_MEASURE_END(ROPE_WORK, k_rope_mark);
    NEXT_DUMP(FIXED_T512_DUMP_K_OUT, s->k_out, KV);
    FIXED_LAP(BIAS_ROPE);

    // The current row lies past the committed length until the call succeeds.
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
    for (size_t g = 0; g < KV_HEADS; ++g) {
        const size_t at = (g * b->capacity + expected) * HEAD;
        memcpy(saved_k8 + g * HEAD, b->k8_rows + at, HEAD);
        memcpy(saved_v8 + g * HEAD, b->v8_rows + at, HEAD);
        saved_sums[g] = b->k_sums[g * b->capacity + expected];
    }
#endif
    convert_row(b, expected, s->k_out, s->v_out);
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
    converted = 1;
#endif
    FIXED_LAP(KV_CONVERT);
    FIXED_LAP(BIAS_ROPE);
    const struct fixed_attention attention = {
        .k8 = b->k8_rows, .v8 = b->v8_rows, .k_sums = b->k_sums, .capacity = b->capacity,
        .len = (size_t)expected + 1, .q = s->q_rope, .q_in = t[T_q_rope], .k = b->k8, .v = b->v8,
        .qk = t[T_qk], .scaled = t[T_scaled_qk], .masked = b->masked_qk, .mask = b->mask,
        .probabilities = t[T_attention_probs], .av = t[T_av], .mask_code = b->mask_code,
        .scale = b->attention_scale, .first = first, .out = s->av,
#ifdef DECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT
        .scale_mask_table = b->scale_mask_table[first ? FIRST : STATEFUL],
#endif
#ifdef DECODER_BLOCK_FIXED_SOFTMAX_LUT
        .softmax_exp_table = b->softmax_exp_table[first ? FIRST : STATEFUL],
#endif
#if defined(DECODER_BLOCK_FIXED_NEXT_DUMP) && DECODER_BLOCK_FIXED_NEXT_DUMP == FIXED_T512_DUMP_QK
        .dump_qk = b->next_dump,
#elif defined(DECODER_BLOCK_FIXED_NEXT_DUMP) && DECODER_BLOCK_FIXED_NEXT_DUMP == FIXED_T512_DUMP_ATTENTION_PROBS
        .dump_probabilities = b->next_dump,
#endif
    };
    if (fixed_pool_attend(b->projector, &attention)) return DECODER_BLOCK_RESOURCE;
    NEXT_DUMP_READY(FIXED_T512_DUMP_QK);
    NEXT_DUMP_READY(FIXED_T512_DUMP_ATTENTION_PROBS);
    NEXT_DUMP(FIXED_T512_DUMP_AV, s->av, HIDDEN);
    FIXED_LAP(ATTENTION);

    if (project(b, W_o, first, s->av, t[T_o_in_2d], t[T_o], s->o))
        return DECODER_BLOCK_RESOURCE;
    NEXT_DUMP(FIXED_T512_DUMP_O, s->o, HIDDEN);
    fixed_add(s->o, t[T_o], s->hidden, t[T_hidden_in], HIDDEN, HIDDEN, t[T_residual1], s->residual);
    NEXT_DUMP(FIXED_T512_DUMP_RESIDUAL1, s->residual, HIDDEN);
    if (fixed_rmsnorm(s->residual, t[T_residual1], b->gamma2, b->norm_bias2,
                      HIDDEN, b->epsilon, t[T_rms2], s->rms)) return DECODER_BLOCK_FORMAT;
    NEXT_DUMP(FIXED_T512_DUMP_RMS2, s->rms, HIDDEN);
    if (project(b, W_gate, first, s->rms, t[T_rms2], t[T_gate], s->gate))
        return DECODER_BLOCK_RESOURCE;
    NEXT_DUMP(FIXED_T512_DUMP_GATE, s->gate, FFN);
    if (project(b, W_up, first, s->rms, t[T_rms2], t[T_up], s->up))
        return DECODER_BLOCK_RESOURCE;
    NEXT_DUMP(FIXED_T512_DUMP_UP, s->up, FFN);
    FIXED_LAP(MIDDLE);
    const struct fixed_ffn ffn = {s->gate, s->up, b->silu[first ? FIRST : STATEFUL], t[T_silu], t[T_up],
                                  t[T_silu_product], s->product};
    if (fixed_pool_swiglu(b->projector, &ffn)) return DECODER_BLOCK_RESOURCE;
    NEXT_DUMP(FIXED_T512_DUMP_SILU_PRODUCT, s->product, FFN);
    FIXED_LAP(SWIGLU);
    // `gate` is reused for the down output.
    if (project(b, W_down, first, s->product, t[T_silu_product], t[T_down], s->gate))
        return DECODER_BLOCK_RESOURCE;
    NEXT_DUMP(FIXED_T512_DUMP_DOWN, s->gate, HIDDEN);
    fixed_add(s->gate, t[T_down], s->residual, t[T_residual1], HIDDEN, HIDDEN, t[T_hidden_out], s->out);
    NEXT_DUMP(FIXED_T512_DUMP_HIDDEN_OUT, s->out, HIDDEN);

    memcpy(b->keys + (size_t)expected * KV, s->k_out, sizeof s->k_out);
    memcpy(b->values + (size_t)expected * KV, s->v_out, sizeof s->v_out);
    memcpy(output, s->out, sizeof s->out);
    b->length = expected + 1;
    FIXED_LAP(COMMIT);
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
#undef NEXT_DUMP
#undef NEXT_DUMP_READY
#undef RESTORE_CURRENT_ROW
#else
#undef NEXT_DUMP
#undef NEXT_DUMP_READY
#endif
    return DECODER_BLOCK_OK;
}

#ifdef DECODER_BLOCK_FIXED_T512_COMMIT_OPT
/* R16-P1-04: Single file-scope struct shared by sender and worker (strict aliasing safe). */
struct fixed_commit_work {
    struct fixed_block *b;
    struct fixed_encoding ke, ve;
    uint16_t *output;
};
#endif

int fixed_block_run(struct fixed_block *b, unsigned expected, unsigned rows,
                    const float *hidden, uint16_t *output) {
    if (!b) return DECODER_BLOCK_ARGUMENT;
    if (b->lifecycle == FIXED_BLOCK_CLEANUP_PENDING) return DECODER_BLOCK_ENGINE_FAULT;
    if (b->lifecycle != FIXED_BLOCK_READY) return DECODER_BLOCK_ARGUMENT;
    if (rows == 1) {
#ifdef DECODER_BLOCK_FIXED_HMX_PROJ
        const int lock_status = fixed_projector_hmx_lock(b->projector);
        if (lock_status) {
            if (fixed_projector_faulted(b->projector) || fixed_projector_cleanup_pending(b->projector))
                b->lifecycle = FIXED_BLOCK_CLEANUP_PENDING;
            return lock_status;
        }
        const int status = run_one(b, expected, hidden, output);
        fixed_projector_hmx_unlock(b->projector);
        if (fixed_projector_faulted(b->projector) || fixed_projector_cleanup_pending(b->projector)) {
            b->lifecycle = FIXED_BLOCK_CLEANUP_PENDING;
            // If run_one already committed (status == OK, b->length == expected + 1), return OK honestly
            // so the caller sees the committed result while all subsequent calls immediately return ENGINE_FAULT.
            // If run_one did NOT commit, report ENGINE_FAULT with unchanged length.
            if (status != DECODER_BLOCK_OK) return DECODER_BLOCK_ENGINE_FAULT;
        }
        return status;
#else
        return run_one(b, expected, hidden, output);
#endif
    }
#ifdef DECODER_BLOCK_FIXED_T512
    if (rows == DECODER_BLOCK_BATCH) {
        if (!b || !b->prefill || !hidden || !output || expected || b->length) return DECODER_BLOCK_ARGUMENT;
        if (fixed_prefill_faulted(b->prefill)) return DECODER_BLOCK_ENGINE_FAULT;
        FIXED_START();
#if !defined(DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL) || \
    (defined(FIXED_RMSNORM_INPUT_MUTATION) && FIXED_RMSNORM_INPUT_MUTATION == 1)
#ifdef DECODER_BLOCK_PROFILE
        const uint64_t input_check_mark = fixed_ticks_now();
#endif
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_HVX
        if (!fixed_input_finite_hvx(hidden, (size_t)DECODER_BLOCK_BATCH * HIDDEN)) return DECODER_BLOCK_NONFINITE;
#else
        for (size_t i = 0; i < (size_t)DECODER_BLOCK_BATCH * HIDDEN; ++i)
            if (!isfinite(hidden[i])) return DECODER_BLOCK_NONFINITE;
#endif
#ifdef DECODER_BLOCK_PROFILE
        fixed_ticks[FIXED_SEG_INPUT_CHECK] += fixed_ticks_now() - input_check_mark;
#endif
#endif
        FIXED_LAP(MIDDLE);
        const int status = fixed_prefill_run(b->prefill, hidden, b->prefill_hidden, b->prefill_keys, b->prefill_values);
        if (status) return status;
        const struct fixed_encoding *t = b->graphs[STATEFUL].t;
#ifdef DECODER_BLOCK_FIXED_T512_COMMIT_OPT
        /* R16-P1-04: Do not touch b->keys/b->values before dispatch succeeds; workers publish
         * from staged prefill_keys/prefill_values only after dispatch admission passes. */
        struct fixed_commit_work cw = {b, t[T_k_expand], t[T_v_expand], output};
        if (fixed_pool_prefill_rows(b->projector, DECODER_BLOCK_BATCH, FIXED_PREFILL_ROWS_COMMIT, &cw))
            return DECODER_BLOCK_RESOURCE;
#else
        const size_t kv_codes = (size_t)DECODER_BLOCK_BATCH * KV;
        memcpy(b->keys, b->prefill_keys, kv_codes * sizeof(*b->keys));
        memcpy(b->values, b->prefill_values, kv_codes * sizeof(*b->values));
        for (size_t g = 0; g < KV_HEADS; ++g)
            for (size_t row = 0; row < DECODER_BLOCK_BATCH; ++row) {
                const size_t at = (g * b->capacity + row) * HEAD;
                fixed_narrow(b->keys + row * KV + g * HEAD, HEAD, t[T_k_expand], b->k8, b->k8_rows + at);
            }
        for (size_t g = 0; g < KV_HEADS; ++g)
            for (size_t row = 0; row < DECODER_BLOCK_BATCH; ++row) {
                const size_t at = (g * b->capacity + row) * HEAD;
                fixed_narrow(b->values + row * KV + g * HEAD, HEAD, t[T_v_expand], b->v8, b->v8_rows + at);
            }
        for (size_t g = 0; g < KV_HEADS; ++g)
            for (size_t row = 0; row < DECODER_BLOCK_BATCH; ++row) {
                const size_t at = (g * b->capacity + row) * HEAD;
                int32_t sum = 0;
                for (size_t d = 0; d < HEAD; ++d) sum += b->k8_rows[at + d];
                b->k_sums[g * b->capacity + row] = sum;
            }
        memcpy(output, b->prefill_hidden, (size_t)DECODER_BLOCK_BATCH * HIDDEN * sizeof(*output));
#endif
        b->length = DECODER_BLOCK_BATCH;
        FIXED_LAP(COMMIT);
        return DECODER_BLOCK_OK;
    }
#endif
    return DECODER_BLOCK_ARGUMENT;
}

#ifdef DECODER_BLOCK_FIXED_T512_COMMIT_OPT
#ifdef __HVX__
static inline int32_t hvx_narrow_64_sum(const uint16_t *src, int32_t cb, uint8_t *dst) {
    HVX_Vector vx;
    memcpy(&vx, src, sizeof(vx));
    const HVX_VectorPair uw = Q6_Wuw_vunpack_Vuh(vx);
    const HVX_Vector vcb = Q6_V_vsplat_R(cb);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector vmax = Q6_V_vsplat_R(255);
    const HVX_Vector lo = Q6_Vw_vmin_VwVw(vmax, Q6_Vw_vmax_VwVw(zero, Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_lo_W(uw), vcb), 8)));
    const HVX_Vector hi = Q6_Vw_vmin_VwVw(vmax, Q6_Vw_vmax_VwVw(zero, Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_hi_W(uw), vcb), 8)));
    const HVX_Vector h16 = Q6_Vh_vpacke_VwVw(hi, lo);
    const HVX_Vector b8 = Q6_Vb_vpacke_VhVh(h16, h16);
    memcpy(dst, &b8, 64);
    HVX_Vector s = Q6_Vw_vadd_VwVw(lo, hi);
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 64));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 32));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, 4));
    return Q6_R_vextract_VR(s, 0);
}

static inline void hvx_narrow_64(const uint16_t *src, int32_t cb, uint8_t *dst) {
    HVX_Vector vx;
    memcpy(&vx, src, sizeof(vx));
    const HVX_VectorPair uw = Q6_Wuw_vunpack_Vuh(vx);
    const HVX_Vector vcb = Q6_V_vsplat_R(cb);
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector vmax = Q6_V_vsplat_R(255);
    const HVX_Vector lo = Q6_Vw_vmin_VwVw(vmax, Q6_Vw_vmax_VwVw(zero, Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_lo_W(uw), vcb), 8)));
    const HVX_Vector hi = Q6_Vw_vmin_VwVw(vmax, Q6_Vw_vmax_VwVw(zero, Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_hi_W(uw), vcb), 8)));
    const HVX_Vector h16 = Q6_Vh_vpacke_VwVw(hi, lo);
    const HVX_Vector b8 = Q6_Vb_vpacke_VhVh(h16, h16);
    memcpy(dst, &b8, 64);
}
#endif

int fixed_prefill_commit_part(const void *context, size_t first, size_t length) {
    const struct fixed_commit_work *cw = (const struct fixed_commit_work *)context;
    struct fixed_block *b = cw->b;
    const size_t end = first + length;
    memcpy(b->keys + first * KV, b->prefill_keys + first * KV, length * KV * sizeof(*b->keys));
    memcpy(b->values + first * KV, b->prefill_values + first * KV, length * KV * sizeof(*b->values));
#if defined(__HVX__) && !(defined(FIXED_MUTATION) && FIXED_MUTATION == 2)
    const int32_t ck = cw->ke.offset - 256 * b->k8.offset;
    const int32_t k_cb = ck + 128 + (ck & 1);
    const int32_t cv = cw->ve.offset - 256 * b->v8.offset;
    const int32_t v_cb = cv + 128 + (cv & 1);
    for (size_t g = 0; g < KV_HEADS; ++g) {
        const size_t base_g = g * b->capacity;
        for (size_t row = first; row < end; ++row) {
            const size_t at = (base_g + row) * HEAD;
            b->k_sums[base_g + row] = hvx_narrow_64_sum(b->prefill_keys + row * KV + g * HEAD, k_cb, b->k8_rows + at);
            hvx_narrow_64(b->prefill_values + row * KV + g * HEAD, v_cb, b->v8_rows + at);
        }
    }
#else
    for (size_t g = 0; g < KV_HEADS; ++g) {
        const size_t base_g = g * b->capacity;
        for (size_t row = first; row < end; ++row) {
            const size_t at = (base_g + row) * HEAD;
            fixed_narrow(b->prefill_keys + row * KV + g * HEAD, HEAD, cw->ke, b->k8, b->k8_rows + at);
            fixed_narrow(b->prefill_values + row * KV + g * HEAD, HEAD, cw->ve, b->v8, b->v8_rows + at);
            int32_t sum = 0;
            for (size_t d = 0; d < HEAD; ++d) sum += b->k8_rows[at + d];
            b->k_sums[base_g + row] = sum;
        }
    }
#endif
    memcpy(cw->output + first * HIDDEN, b->prefill_hidden + first * HIDDEN,
           length * HIDDEN * sizeof(*cw->output));
    return 0;
}
#endif

#if defined(DECODER_BLOCK_FIXED_T512_DUMP) || defined(DECODER_BLOCK_FIXED_NEXT_DUMP)
int fixed_block_read_dump(const struct fixed_block *b, uint16_t *output, size_t count) {
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
    if (!b || !output || !b->next_dump_ready || count != FIXED_NEXT_DUMP_CODES) return DECODER_BLOCK_ARGUMENT;
    memcpy(output, b->next_dump, count * sizeof(*output));
    return DECODER_BLOCK_OK;
#else
    if (!b || !b->prefill || !output) return DECODER_BLOCK_ARGUMENT;
    size_t available = 0;
    const uint16_t *dump = fixed_prefill_dump(b->prefill, &available);
    if (!dump || count != available) return DECODER_BLOCK_ARGUMENT;
    memcpy(output, dump, count * sizeof(*output));
    return DECODER_BLOCK_OK;
#endif
}
#endif

#if defined(DECODER_BLOCK_FIXED_T512) && defined(FIXED_PREFILL_TEST_HOOKS)
uint64_t fixed_block_test_state_digest(const struct fixed_block *b) {
    if (!b) return 0;
    uint64_t hash = UINT64_C(1469598103934665603);
#define HASH_BYTES(pointer, count) do { \
    const uint8_t *bytes_ = (const uint8_t *)(pointer); \
    for (size_t i_ = 0; i_ < (count); ++i_) { hash ^= bytes_[i_]; hash *= UINT64_C(1099511628211); } \
} while (0)
    HASH_BYTES(b->keys, (size_t)b->capacity * KV * sizeof(*b->keys));
    HASH_BYTES(b->values, (size_t)b->capacity * KV * sizeof(*b->values));
    HASH_BYTES(b->k8_rows, (size_t)b->capacity * KV);
    HASH_BYTES(b->v8_rows, (size_t)b->capacity * KV);
    HASH_BYTES(b->k_sums, (size_t)b->capacity * KV_HEADS * sizeof(*b->k_sums));
    HASH_BYTES(&b->length, sizeof(b->length));
#undef HASH_BYTES
    return hash;
}
#endif
