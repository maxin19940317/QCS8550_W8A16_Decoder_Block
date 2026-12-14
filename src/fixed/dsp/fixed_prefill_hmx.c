#include "fixed_prefill_hmx.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { TILE = 32, ALIGN = 128, MAX_WIDTH = 4864, MAX_OUTPUTS = 4864 };
enum { ATTENTION_ROWS = 64, ATTENTION_HEADS = 14, ATTENTION_GROUPS = 2,
       ATTENTION_HEAD = 64, ATTENTION_HIDDEN = 896, ATTENTION_KEYS = 512 };
#ifdef FIXED_PREFILL_HMX_PROBE_CROP
static const int required_widths[FIXED_PREFILL_OPS] = {128, 128, 128, 128, 128, 128, 128};
static const int required_outputs[FIXED_PREFILL_OPS] = {32, 32, 32, 32, 32, 32, 32};
#else
static const int required_widths[FIXED_PREFILL_OPS] = {896, 896, 896, 896, 896, 896, 4864};
static const int required_outputs[FIXED_PREFILL_OPS] = {896, 128, 128, 896, 4864, 4864, 896};
#endif

static int multiply_size(size_t a, size_t b, size_t *result) {
    if (!result || (a && b > SIZE_MAX / a)) return -1;
    *result = a * b;
    return 0;
}

static int valid_shape(const int *widths, const int *outputs, size_t ops) {
    if (!widths || !outputs || ops != FIXED_PREFILL_OPS) return 0;
    for (size_t i = 0; i < ops; ++i)
        if (widths[i] != required_widths[i] || outputs[i] != required_outputs[i] ||
            widths[i] <= 0 || outputs[i] <= 0 || widths[i] % 128 || outputs[i] % TILE)
            return 0;
    return 1;
}

static int valid_encoding(struct fixed_encoding e) {
    return isfinite(e.scale) && e.scale > 0;
}

static uint16_t requantize(double real, struct fixed_encoding out) {
    const double code = floor(real / out.scale - out.offset + 0.5);
    return (uint16_t)(code < 0 ? 0 : code > UINT16_MAX ? UINT16_MAX : code);
}

static int mix_add_parameters(struct fixed_encoding ea, struct fixed_encoding eb,
                              struct fixed_encoding out, int64_t *ia, int64_t *ib,
                              int *shift) {
    const double ma = ea.scale / out.scale, mb = eb.scale / out.scale;
    if (!isfinite(ma) || !isfinite(mb) || ma <= 0 || mb <= 0 || !ia || !ib || !shift) return -1;
    int exponent = 0;
    frexp(ma > mb ? ma : mb, &exponent);
    *shift = 15 - exponent;
    if (*shift <= 0 || *shift >= 63) return -1;
    const double da = floor(ldexp(ma, *shift) + 0.5);
    const double db = floor(ldexp(mb, *shift) + 0.5);
    if (!isfinite(da) || !isfinite(db) || da < 0 || db < 0 ||
        da >= 0x1p63 || db >= 0x1p63) return -1;
    *ia = (int64_t)da;
    *ib = (int64_t)db;
    const int64_t max_a = llabs((int64_t)ea.offset) > llabs((int64_t)UINT16_MAX + ea.offset)
                              ? llabs((int64_t)ea.offset)
                              : llabs((int64_t)UINT16_MAX + ea.offset);
    const int64_t max_b = llabs((int64_t)eb.offset) > llabs((int64_t)UINT16_MAX + eb.offset)
                              ? llabs((int64_t)eb.offset)
                              : llabs((int64_t)UINT16_MAX + eb.offset);
    if ((*ia && max_a > INT64_MAX / *ia) || (*ib && max_b > INT64_MAX / *ib)) return -1;
    const int64_t bound_a = max_a * *ia, bound_b = max_b * *ib;
    return bound_a > INT64_MAX - bound_b ? -1 : 0;
}

static uint16_t mix_add_code(uint16_t a, struct fixed_encoding ea, int64_t ia,
                             uint16_t b, struct fixed_encoding eb, int64_t ib,
                             int shift, struct fixed_encoding out) {
    const int64_t sum = ((int64_t)a + ea.offset) * ia + ((int64_t)b + eb.offset) * ib;
    const int64_t mixed = (sum + ((int64_t)1 << (shift - 1))) >> shift;
    const int64_t code = mixed - out.offset;
    return (uint16_t)(code < 0 ? 0 : code > UINT16_MAX ? UINT16_MAX : code);
}

static uint16_t attention_product_code(int64_t product, int64_t weight_sum,
                                       int32_t input_offset, double multiplier,
                                       struct fixed_encoding out) {
    const int64_t acc = ((product >> 8) + ((weight_sum * input_offset + 127) >> 8)) * 256;
    const double value = (double)acc * multiplier;
    const double code = floor(floor(value * 256 + 0.5) / 256 + 0.5) - out.offset;
    return (uint16_t)(code < 0 ? 0 : code > UINT16_MAX ? UINT16_MAX : code);
}

#ifdef FIXED_PREFILL_HMX_FAKE

struct fake_op {
    int width, outputs;
    size_t nonzero;
    size_t *offsets;
    int32_t *indices;
    int8_t *values;
    int32_t *row_sums;
};

struct fixed_prefill_hmx {
    struct fake_op op[FIXED_PREFILL_OPS];
    int64_t *sum;
    int locked;
};

enum { FAKE_MAX_ALLOCATIONS = 2 + 4 * FIXED_PREFILL_OPS };
static int fake_live, fake_calls, fake_failure = -1, fake_reverse_ok = 1;
static void *fake_allocations[FAKE_MAX_ALLOCATIONS];

void fixed_prefill_hmx_fake_reset(void) {
    if (fake_live) {
        fake_reverse_ok = 0;
        return;
    }
    fake_calls = 0;
    fake_failure = -1;
    fake_reverse_ok = 1;
}

void fixed_prefill_hmx_fake_fail_after(int allocation) { fake_failure = allocation; }
int fixed_prefill_hmx_fake_live_allocations(void) { return fake_live; }
int fixed_prefill_hmx_fake_reverse_cleanup_ok(void) { return fake_reverse_ok; }

static void *allocate(size_t bytes) {
    if (fake_failure >= 0 && fake_calls++ == fake_failure) return NULL;
    void *p = calloc(1, bytes);
    if (p) {
        if (fake_live >= FAKE_MAX_ALLOCATIONS) {
            free(p);
            return NULL;
        }
        fake_allocations[fake_live++] = p;
    }
    return p;
}

static void release(void *p) {
    if (!p) return;
    if (!fake_live || fake_allocations[fake_live - 1] != p) fake_reverse_ok = 0;
    else --fake_live;
    free(p);
}

static int prepare_fake(struct fake_op *op, const int8_t *weights, int width, int outputs) {
    size_t entries;
    if (!weights || multiply_size((size_t)width, (size_t)outputs, &entries)) return -1;
    size_t nonzero = 0;
    for (size_t i = 0; i < entries; ++i) nonzero += weights[i] != 0;
    size_t offset_bytes, index_bytes;
    if (multiply_size((size_t)outputs + 1, sizeof(*op->offsets), &offset_bytes) ||
        multiply_size(nonzero, sizeof(*op->indices), &index_bytes)) return -1;
    op->offsets = allocate(offset_bytes);
    op->indices = allocate(index_bytes ? index_bytes : 1);
    op->values = allocate(nonzero ? nonzero : 1);
    op->row_sums = allocate((size_t)outputs * sizeof(*op->row_sums));
    if (!op->offsets || !op->indices || !op->values || !op->row_sums) return -1;
    op->width = width;
    op->outputs = outputs;
    op->nonzero = nonzero;
    size_t at = 0;
    for (int n = 0; n < outputs; ++n) {
        op->offsets[n] = at;
        int32_t row_sum = 0;
        for (int k = 0; k < width; ++k) {
            const int8_t value = weights[(size_t)n * width + k];
            row_sum += value;
            if (value) {
                op->indices[at] = k;
                op->values[at++] = value;
            }
        }
        op->row_sums[n] = row_sum;
    }
    op->offsets[outputs] = at;
    return at == nonzero ? 0 : -1;
}

void fixed_prefill_hmx_destroy(struct fixed_prefill_hmx *h) {
    if (!h) return;
    h->locked = 0;
    for (int i = FIXED_PREFILL_OPS - 1; i >= 0; --i) {
        release(h->op[i].row_sums);
        release(h->op[i].values);
        release(h->op[i].indices);
        release(h->op[i].offsets);
    }
    release(h->sum);
    release(h);
}

int fixed_prefill_hmx_create(const int8_t *const weights[FIXED_PREFILL_OPS],
                             const int widths[FIXED_PREFILL_OPS],
                             const int outputs[FIXED_PREFILL_OPS], size_t ops,
                             struct fixed_prefill_hmx **out) {
    if (!weights || !out || !valid_shape(widths, outputs, ops)) return -1;
    for (size_t i = 0; i < ops; ++i) if (!weights[i]) return -1;
    size_t sum_count, sum_bytes;
    if (multiply_size(FIXED_PREFILL_ROWS, MAX_OUTPUTS, &sum_count) ||
        multiply_size(sum_count, sizeof(int64_t), &sum_bytes)) return -1;
    struct fixed_prefill_hmx *h = allocate(sizeof(*h));
    if (!h) return -1;
    h->sum = allocate(sum_bytes);
    if (!h->sum) goto failed;
    for (size_t i = 0; i < ops; ++i)
        if (prepare_fake(&h->op[i], weights[i], widths[i], outputs[i])) goto failed;
    *out = h;
    return 0;
failed:
    fixed_prefill_hmx_destroy(h);
    return -1;
}

int fixed_prefill_hmx_lock(struct fixed_prefill_hmx *h) {
    if (!h || h->locked) return -1;
    h->locked = 1;
    return 0;
}

void fixed_prefill_hmx_unlock(struct fixed_prefill_hmx *h) {
    if (h) h->locked = 0;
}

int fixed_prefill_hmx_project(struct fixed_prefill_hmx *h, int op,
                              const uint16_t *input, size_t rows,
                              const int64_t **sums) {
    if (!h || !h->locked || op < 0 || op >= FIXED_PREFILL_OPS || !input || !sums ||
        rows != FIXED_PREFILL_ROWS || ((uintptr_t)input & (ALIGN - 1))) return -1;
    const struct fake_op *p = &h->op[op];
    for (size_t row = 0; row < rows; ++row)
        for (int n = 0; n < p->outputs; ++n) {
            int64_t value = 0;
            for (size_t i = p->offsets[n]; i < p->offsets[n + 1]; ++i) {
                const uint16_t code = input[row * (size_t)p->width + p->indices[i]];
                const uint8_t low = (uint8_t)code, high = (uint8_t)(code >> 8);
#ifdef FIXED_PREFILL_HMX_SWAP_PLANES
                value += (int64_t)p->values[i] * high + 256 * (int64_t)p->values[i] * low;
#else
                value += (int64_t)p->values[i] * low + 256 * (int64_t)p->values[i] * high;
#endif
            }
            h->sum[row * (size_t)p->outputs + n] = value;
        }
    *sums = h->sum;
    return 0;
}

static int qk_backend(struct fixed_prefill_hmx *h, const uint16_t *query,
                      size_t first, const uint8_t *key, const int32_t *key_sum,
                      struct fixed_encoding qe, struct fixed_encoding ke,
                      struct fixed_encoding out, uint16_t *stage) {
    (void)h;
    const double multiplier = qe.scale * ke.scale / out.scale;
    for (size_t head = 0; head < ATTENTION_HEADS; ++head) {
#ifdef FIXED_PREFILL_ATTENTION_LAYOUT_MUTATION
        const size_t group = (head / 7) ^ 1u;
#else
        const size_t group = head / 7;
#endif
        for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
            const uint16_t *q = query + row * ATTENTION_HIDDEN + head * ATTENTION_HEAD;
            int64_t q_total = 0;
            for (size_t d = 0; d < ATTENTION_HEAD; ++d) q_total += q[d];
            const size_t visible = first + row + 1;
            for (size_t col = 0; col < visible; ++col) {
                int64_t product = 0;
                for (size_t d = 0; d < ATTENTION_HEAD; ++d)
                    product += (int64_t)key[col * ATTENTION_GROUPS * ATTENTION_HEAD +
                                           group * ATTENTION_HEAD + d] * q[d];
#ifndef FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION
                product += (int64_t)ke.offset * q_total;
#endif
                const int64_t sum = key_sum[col * ATTENTION_GROUPS + group] +
                                    (int64_t)ATTENTION_HEAD * ke.offset;
                stage[(head * ATTENTION_ROWS + row) * ATTENTION_KEYS + col] =
                    attention_product_code(product, sum, qe.offset, multiplier, out);
            }
        }
    }
    return 0;
}

static int av_backend(struct fixed_prefill_hmx *h, const uint16_t *probability,
                      size_t first, const uint8_t *value, struct fixed_encoding pe,
                      struct fixed_encoding ve, struct fixed_encoding out,
                      uint16_t *stage) {
    (void)h;
    const double multiplier = pe.scale * ve.scale / out.scale;
    for (size_t head = 0; head < ATTENTION_HEADS; ++head) {
#ifdef FIXED_PREFILL_ATTENTION_LAYOUT_MUTATION
        const size_t group = (head / 7) ^ 1u;
#else
        const size_t group = head / 7;
#endif
        for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
            const size_t visible = first + row + 1;
            const uint16_t *p = probability + (head * ATTENTION_ROWS + row) * ATTENTION_KEYS;
            int64_t p_total = 0;
            for (size_t col = 0; col < visible; ++col) p_total += p[col];
            for (size_t d = 0; d < ATTENTION_HEAD; ++d) {
                int64_t product = 0, column = 0;
                for (size_t col = 0; col < visible; ++col) {
                    const uint8_t v = value[col * ATTENTION_GROUPS * ATTENTION_HEAD +
                                            group * ATTENTION_HEAD + d];
                    product += (int64_t)v * p[col];
                    column += v;
                }
#ifndef FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION
                product += (int64_t)ve.offset * p_total;
#endif
                const int64_t sum = column + (int64_t)visible * ve.offset;
                stage[row * ATTENTION_HIDDEN + head * ATTENTION_HEAD + d] =
                    attention_product_code(product, sum, pe.offset, multiplier, out);
            }
        }
    }
    return 0;
}

#else

#include <HAP_compute_res.h>
#include <HAP_power.h>
#include <hexagon_types.h>
#include <hexkl_micro.h>
#include <hvx_hexagon_protos.h>

enum { ACT_TILE = FIXED_PREFILL_ROWS * TILE, WEIGHT_TILE = TILE * TILE,
       RESULT_BYTES = FIXED_PREFILL_ROWS * TILE * 4, ACQUIRE_TIMEOUT_US = 100000 };
enum { LO_AT = 0, HI_AT = LO_AT + MAX_WIDTH / TILE * ACT_TILE,
       WEIGHT_AT = HI_AT + MAX_WIDTH / TILE * ACT_TILE,
       RESULT_AT = WEIGHT_AT + MAX_WIDTH / TILE * WEIGHT_TILE,
       CONFIG_AT = RESULT_AT + 2 * RESULT_BYTES };

struct fixed_hmx_op {
    uint8_t *tiles;
    int32_t *row_sums;
    int width, outputs;
};

struct fixed_prefill_hmx {
    unsigned context;
    uint8_t *vtcm;
    int powered, locked;
    struct fixed_hmx_op op[FIXED_PREFILL_OPS];
    int64_t *sum;
};

static int power(void *context, int on) {
    HAP_power_request_t request;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_HMX;
    request.hmx.power_up = on;
    return HAP_power_set(context, &request);
}

static void *aligned_allocate(size_t alignment, size_t bytes) {
    if (!bytes || bytes > SIZE_MAX - alignment) return NULL;
    return memalign(alignment, bytes);
}

static int prepare(struct fixed_hmx_op *op, const int8_t *weights, int width, int outputs) {
    size_t tile_bytes, row_sum_bytes, column_bytes;
    if (!weights || multiply_size((size_t)width, (size_t)outputs, &tile_bytes) ||
        multiply_size((size_t)outputs, sizeof(*op->row_sums), &row_sum_bytes) ||
        multiply_size((size_t)width, TILE, &column_bytes)) return -1;
    op->width = width;
    op->outputs = outputs;
    op->tiles = aligned_allocate(2048, tile_bytes);
    op->row_sums = aligned_allocate(ALIGN, row_sum_bytes);
    int8_t *column = aligned_allocate(ALIGN, column_bytes);
    if (!op->tiles || !op->row_sums || !column) { free(column); return -1; }
    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    int rc = 0;
    for (int c = 0; !rc && c < outputs / TILE; ++c) {
        for (int n = 0; n < TILE; ++n) {
            const int8_t *row = weights + (size_t)(c * TILE + n) * width;
            int32_t sum = 0;
            for (int k = 0; k < width; ++k) {
                column[(size_t)k * TILE + n] = row[k];
                sum += row[k];
            }
            op->row_sums[c * TILE + n] = sum;
        }
        for (int g = 0; !rc && g < width / TILE; ++g)
            rc = hexkl_micro_hmx_rm_to_wh_i8(op->tiles, (size_t)c * chunk + (size_t)g * WEIGHT_TILE,
                                              column, g, 0, TILE);
    }
    free(column);
    return rc;
}

void fixed_prefill_hmx_destroy(struct fixed_prefill_hmx *h) {
    if (!h) return;
    if (h->locked && h->context) HAP_compute_res_hmx_unlock(h->context);
    if (h->context) HAP_compute_res_release(h->context);
    if (h->powered) power(h, 0);
    for (int i = FIXED_PREFILL_OPS - 1; i >= 0; --i) {
        free(h->op[i].row_sums);
        free(h->op[i].tiles);
    }
    free(h->sum);
    free(h);
}

int fixed_prefill_hmx_create(const int8_t *const weights[FIXED_PREFILL_OPS],
                             const int widths[FIXED_PREFILL_OPS],
                             const int outputs[FIXED_PREFILL_OPS], size_t ops,
                             struct fixed_prefill_hmx **out) {
    if (!weights || !out || !valid_shape(widths, outputs, ops)) return -1;
    for (size_t i = 0; i < ops; ++i) if (!weights[i]) return -1;
    size_t sum_count, sum_bytes, vtcm_bytes;
    if (multiply_size(FIXED_PREFILL_ROWS, MAX_OUTPUTS, &sum_count) ||
        multiply_size(sum_count, sizeof(int64_t), &sum_bytes)) return -1;
    struct fixed_prefill_hmx *h = calloc(1, sizeof(*h));
    if (!h) return -1;
    h->sum = aligned_allocate(ALIGN, sum_bytes);
    if (!h->sum) goto failed;
    for (size_t i = 0; i < ops; ++i)
        if (prepare(&h->op[i], weights[i], widths[i], outputs[i])) goto failed;
    if (power(h, 1)) goto failed;
    h->powered = 1;
    const size_t config = hexkl_micro_hmx_config_size();
    if ((size_t)CONFIG_AT > SIZE_MAX - config) goto failed;
    vtcm_bytes = (size_t)CONFIG_AT + config;
    if (vtcm_bytes > UINT32_MAX) goto failed;
    compute_res_attr_t attr;
    if (HAP_compute_res_attr_init(&attr) ||
        HAP_compute_res_attr_set_vtcm_param(&attr, (uint32_t)vtcm_bytes, 1) ||
        HAP_compute_res_attr_set_hmx_param(&attr, 1)) goto failed;
    h->context = HAP_compute_res_acquire(&attr, ACQUIRE_TIMEOUT_US);
    if (!h->context) goto failed;
    h->vtcm = HAP_compute_res_attr_get_vtcm_ptr(&attr);
    if (!h->vtcm) goto failed;
    *out = h;
    return 0;
failed:
    fixed_prefill_hmx_destroy(h);
    return -1;
}

int fixed_prefill_hmx_lock(struct fixed_prefill_hmx *h) {
    if (!h || h->locked || !h->context || !h->vtcm) return -1;
    if (HAP_compute_res_hmx_lock(h->context)) return -1;
    if (hexkl_micro_hmx_setup_acc_read_int32(h->vtcm, CONFIG_AT)) {
        HAP_compute_res_hmx_unlock(h->context);
        return -1;
    }
    h->locked = 1;
    return 0;
}

void fixed_prefill_hmx_unlock(struct fixed_prefill_hmx *h) {
    if (!h || !h->locked) return;
    HAP_compute_res_hmx_unlock(h->context);
    h->locked = 0;
}

static void store_rows(uint8_t *to, const HVX_Vector v[4]) {
    const HVX_VectorPair ab = Q6_W_vshuff_VVR(v[1], v[0], 32);
    const HVX_VectorPair cd = Q6_W_vshuff_VVR(v[3], v[2], 32);
    const HVX_VectorPair even = Q6_W_vshuff_VVR(Q6_V_lo_W(cd), Q6_V_lo_W(ab), 64);
    const HVX_VectorPair odd = Q6_W_vshuff_VVR(Q6_V_hi_W(cd), Q6_V_hi_W(ab), 64);
    *(HVX_Vector *)to = Q6_V_lo_W(even);
    *(HVX_Vector *)(to + ACT_TILE) = Q6_V_lo_W(odd);
    *(HVX_Vector *)(to + 2 * ACT_TILE) = Q6_V_hi_W(even);
    *(HVX_Vector *)(to + 3 * ACT_TILE) = Q6_V_hi_W(odd);
}

static void load_activation(uint8_t *vtcm, const uint16_t *input, int width) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x00ff00ff);
    for (int row = 0; row < FIXED_PREFILL_ROWS; row += 4)
        for (int block = 0; block < width / 128; ++block) {
            HVX_Vector lo[4], hi[4];
            for (int lane = 0; lane < 4; ++lane) {
                const HVX_Vector *v = (const HVX_Vector *)(input + (size_t)(row + lane) * width) + 2 * block;
                lo[lane] = Q6_Vub_vpack_VhVh_sat(Q6_V_vand_VV(v[1], mask), Q6_V_vand_VV(v[0], mask));
                hi[lane] = Q6_Vub_vpack_VhVh_sat(Q6_Vuh_vlsr_VuhR(v[1], 8),
                                                  Q6_Vuh_vlsr_VuhR(v[0], 8));
            }
            const int at = 4 * block * ACT_TILE + row * TILE;
            store_rows(vtcm + LO_AT + at, lo);
            store_rows(vtcm + HI_AT + at, hi);
        }
}

static void merge_row(const HVX_Vector *low, const HVX_Vector *high, int64_t *sum) {
    const HVX_Vector lo = *low, hi = *high;
#ifdef FIXED_PREFILL_HMX_SWAP_PLANES
    const HVX_Vector shifted = Q6_Vw_vasl_VwR(lo, 8);
    const HVX_Vector value = Q6_Vw_vadd_VwVw(hi, shifted);
    HVX_Vector top = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(hi, 31), Q6_Vw_vasr_VwR(lo, 24));
#else
    const HVX_Vector shifted = Q6_Vw_vasl_VwR(hi, 8);
    const HVX_Vector value = Q6_Vw_vadd_VwVw(lo, shifted);
    HVX_Vector top = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(lo, 31), Q6_Vw_vasr_VwR(hi, 24));
#endif
    top = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VuwVuw(shifted, value), top, Q6_V_vsplat_R(1));
    const HVX_VectorPair pair = Q6_W_vshuff_VVR(top, value, -4);
    ((HVX_Vector *)sum)[0] = Q6_V_lo_W(pair);
    ((HVX_Vector *)sum)[1] = Q6_V_hi_W(pair);
}

int fixed_prefill_hmx_project(struct fixed_prefill_hmx *h, int op,
                              const uint16_t *input, size_t rows,
                              const int64_t **sums) {
    if (!h || !h->locked || op < 0 || op >= FIXED_PREFILL_OPS || !input || !sums ||
        rows != FIXED_PREFILL_ROWS || ((uintptr_t)input & (ALIGN - 1))) return -1;
    const int width = h->op[op].width, outputs = h->op[op].outputs;
    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    load_activation(h->vtcm, input, width);
    for (int tile = 0; tile < outputs / TILE; ++tile) {
        const uint8_t *weights = h->op[op].tiles + (size_t)tile * chunk;
        for (size_t i = 0; i < chunk / sizeof(HVX_Vector); ++i)
            ((HVX_Vector *)(h->vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
        for (int plane = 0; plane < 2; ++plane) {
            const int activation = plane ? HI_AT : LO_AT;
            hexkl_micro_hmx_acc_clear_int32();
            for (int k = 0; k < width / TILE; ++k)
                if (hexkl_micro_hmx_mm_u8i8(h->vtcm, activation + k * ACT_TILE,
                                            WEIGHT_AT + k * WEIGHT_TILE)) return -1;
            if (hexkl_micro_hmx_acc_read_int32(h->vtcm, CONFIG_AT,
                                               RESULT_AT + plane * RESULT_BYTES)) return -1;
        }
        for (int row = 0; row < FIXED_PREFILL_ROWS; ++row)
            merge_row((const HVX_Vector *)(h->vtcm + RESULT_AT) + row,
                      (const HVX_Vector *)(h->vtcm + RESULT_AT + RESULT_BYTES) + row,
                      h->sum + (size_t)row * outputs + tile * TILE);
    }
    *sums = h->sum;
    return 0;
}

static void load_attention(uint8_t *vtcm, const uint16_t *input, size_t stride,
                           size_t rows, size_t width) {
    for (size_t tile = 0; tile < width / TILE; ++tile)
        for (size_t row = 0; row < ATTENTION_ROWS; ++row)
            for (size_t d = 0; d < TILE; ++d) {
                const uint16_t code = row < rows ? input[row * stride + tile * TILE + d] : 0;
                vtcm[LO_AT + tile * ACT_TILE + row * TILE + d] = (uint8_t)code;
                vtcm[HI_AT + tile * ACT_TILE + row * TILE + d] = (uint8_t)(code >> 8);
            }
}

static int run_attention_tile(struct fixed_prefill_hmx *h, const uint8_t *packed,
                              size_t inner_tiles, size_t output_tile) {
    const size_t chunk = inner_tiles * WEIGHT_TILE;
    const uint8_t *weights = packed + output_tile * chunk;
    for (size_t i = 0; i < chunk / sizeof(HVX_Vector); ++i)
        ((HVX_Vector *)(h->vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
    for (int plane = 0; plane < 2; ++plane) {
        hexkl_micro_hmx_acc_clear_int32();
        const int activation = plane ? HI_AT : LO_AT;
        for (size_t k = 0; k < inner_tiles; ++k)
            if (hexkl_micro_hmx_mm_u8i8(h->vtcm, activation + k * ACT_TILE,
                                        WEIGHT_AT + k * WEIGHT_TILE)) return -1;
        if (hexkl_micro_hmx_acc_read_int32(h->vtcm, CONFIG_AT,
                                           RESULT_AT + plane * RESULT_BYTES)) return -1;
    }
    return 0;
}

static int pack_attention_weights(const int8_t *matrix, size_t width, size_t outputs,
                                  uint8_t *packed) {
    for (size_t n = 0; n < outputs / TILE; ++n)
        for (size_t k = 0; k < width / TILE; ++k)
            if (hexkl_micro_hmx_rm_to_wh_i8(packed,
                    (n * (width / TILE) + k) * WEIGHT_TILE, matrix, (int)k, (int)n,
                    (int)outputs)) return -1;
    return 0;
}

static int qk_backend(struct fixed_prefill_hmx *h, const uint16_t *query,
                      size_t first, const uint8_t *key, const int32_t *key_sum,
                      struct fixed_encoding qe, struct fixed_encoding ke,
                      struct fixed_encoding out, uint16_t *stage) {
    const size_t visible_max = first + ATTENTION_ROWS;
    const size_t outputs = (visible_max + TILE - 1) / TILE * TILE;
    const size_t matrix_bytes = ATTENTION_HEAD * outputs;
    int8_t *matrix = aligned_allocate(ALIGN, matrix_bytes);
    uint8_t *packed = aligned_allocate(2048, matrix_bytes);
    uint16_t *qrows = aligned_allocate(ALIGN, ATTENTION_ROWS * ATTENTION_HEAD * sizeof(*qrows));
    if (!matrix || !packed || !qrows) { free(qrows); free(packed); free(matrix); return -1; }
    const double multiplier = qe.scale * ke.scale / out.scale;
    int rc = 0;
    for (size_t group = 0; !rc && group < ATTENTION_GROUPS; ++group) {
#ifdef FIXED_PREFILL_ATTENTION_LAYOUT_MUTATION
        const size_t source_group = group ^ 1u;
#else
        const size_t source_group = group;
#endif
        memset(matrix, 0, matrix_bytes);
        for (size_t d = 0; d < ATTENTION_HEAD; ++d)
            for (size_t col = 0; col < visible_max; ++col)
                matrix[d * outputs + col] = (int8_t)(key[col * ATTENTION_GROUPS * ATTENTION_HEAD +
                                                        source_group * ATTENTION_HEAD + d] - 128);
        rc = pack_attention_weights(matrix, ATTENTION_HEAD, outputs, packed);
        for (size_t qh = 0; !rc && qh < 7; ++qh) {
            int64_t q_total[ATTENTION_ROWS] = {0};
            for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
                memcpy(qrows + row * ATTENTION_HEAD,
                       query + row * ATTENTION_HIDDEN + (group * 7 + qh) * ATTENTION_HEAD,
                       ATTENTION_HEAD * sizeof(*qrows));
                for (size_t d = 0; d < ATTENTION_HEAD; ++d)
                    q_total[row] += qrows[row * ATTENTION_HEAD + d];
            }
            load_attention(h->vtcm, qrows, ATTENTION_HEAD, ATTENTION_ROWS, ATTENTION_HEAD);
            for (size_t tile = 0; !rc && tile < outputs / TILE; ++tile) {
                rc = run_attention_tile(h, packed, ATTENTION_HEAD / TILE, tile);
                const int32_t *low = (const int32_t *)(h->vtcm + RESULT_AT);
                const int32_t *high = (const int32_t *)(h->vtcm + RESULT_AT + RESULT_BYTES);
                for (size_t row = 0; !rc && row < ATTENTION_ROWS; ++row) {
                    const size_t visible = first + row + 1;
                    for (size_t lane = 0; lane < TILE && tile * TILE + lane < visible; ++lane) {
                        const size_t col = tile * TILE + lane;
                        int64_t product = low[row * TILE + lane] +
                                          256ll * high[row * TILE + lane];
#ifndef FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION
                        product += 128ll * q_total[row] + (int64_t)ke.offset * q_total[row];
#endif
                        const int64_t sum = key_sum[col * ATTENTION_GROUPS + source_group] +
                                            (int64_t)ATTENTION_HEAD * ke.offset;
                        stage[((group * 7 + qh) * ATTENTION_ROWS + row) * ATTENTION_KEYS + col] =
                            attention_product_code(product, sum, qe.offset, multiplier, out);
                    }
                }
            }
        }
    }
    free(qrows); free(packed); free(matrix);
    return rc;
}

static int av_backend(struct fixed_prefill_hmx *h, const uint16_t *probability,
                      size_t first, const uint8_t *value, struct fixed_encoding pe,
                      struct fixed_encoding ve, struct fixed_encoding out,
                      uint16_t *stage) {
    const size_t width = first + ATTENTION_ROWS;
    const size_t matrix_bytes = width * ATTENTION_HEAD;
    int8_t *matrix = aligned_allocate(ALIGN, matrix_bytes);
    uint8_t *packed = aligned_allocate(2048, matrix_bytes);
    uint16_t *activation = aligned_allocate(ALIGN, ATTENTION_ROWS * width * sizeof(*activation));
    if (!matrix || !packed || !activation) { free(activation); free(packed); free(matrix); return -1; }
    const double multiplier = pe.scale * ve.scale / out.scale;
    int rc = 0;
    for (size_t group = 0; !rc && group < ATTENTION_GROUPS; ++group) {
#ifdef FIXED_PREFILL_ATTENTION_LAYOUT_MUTATION
        const size_t source_group = group ^ 1u;
#else
        const size_t source_group = group;
#endif
        for (size_t col = 0; col < width; ++col)
            for (size_t d = 0; d < ATTENTION_HEAD; ++d)
                matrix[col * ATTENTION_HEAD + d] = (int8_t)(value[col * ATTENTION_GROUPS * ATTENTION_HEAD +
                                                              source_group * ATTENTION_HEAD + d] - 128);
        rc = pack_attention_weights(matrix, width, ATTENTION_HEAD, packed);
        for (size_t qh = 0; !rc && qh < 7; ++qh) {
            const size_t head = group * 7 + qh;
            memset(activation, 0, ATTENTION_ROWS * width * sizeof(*activation));
            int64_t p_total[ATTENTION_ROWS] = {0};
            for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
                const size_t visible = first + row + 1;
                const uint16_t *p = probability + (head * ATTENTION_ROWS + row) * ATTENTION_KEYS;
                memcpy(activation + row * width, p, visible * sizeof(*p));
                for (size_t col = 0; col < visible; ++col) p_total[row] += p[col];
            }
            load_attention(h->vtcm, activation, width, ATTENTION_ROWS, width);
            for (size_t tile = 0; !rc && tile < ATTENTION_HEAD / TILE; ++tile) {
                rc = run_attention_tile(h, packed, width / TILE, tile);
                const int32_t *low = (const int32_t *)(h->vtcm + RESULT_AT);
                const int32_t *high = (const int32_t *)(h->vtcm + RESULT_AT + RESULT_BYTES);
                for (size_t row = 0; !rc && row < ATTENTION_ROWS; ++row) {
                    const size_t visible = first + row + 1;
                    for (size_t lane = 0; lane < TILE; ++lane) {
                        const size_t d = tile * TILE + lane;
                        int64_t product = low[row * TILE + lane] + 256ll * high[row * TILE + lane];
#ifndef FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION
                        product += 128ll * p_total[row] + (int64_t)ve.offset * p_total[row];
#endif
                        int64_t column = 0;
                        for (size_t col = 0; col < visible; ++col)
                            column += value[col * ATTENTION_GROUPS * ATTENTION_HEAD +
                                            source_group * ATTENTION_HEAD + d];
                        stage[row * ATTENTION_HIDDEN + head * ATTENTION_HEAD + d] =
                            attention_product_code(product, column + (int64_t)visible * ve.offset,
                                                   pe.offset, multiplier, out);
                    }
                }
            }
        }
    }
    free(activation); free(packed); free(matrix);
    return rc;
}

#endif

int fixed_prefill_hmx_qk(struct fixed_prefill_hmx *h, const uint16_t *query,
                         size_t rows, size_t first, const uint8_t *key,
                         const int32_t *key_sum, struct fixed_encoding query_encoding,
                         struct fixed_encoding key_encoding, struct fixed_encoding out,
                         uint16_t *score) {
    if (!h || !h->locked || !query || !key || !key_sum || !score || rows != ATTENTION_ROWS ||
        first % ATTENTION_ROWS || first > ATTENTION_KEYS - ATTENTION_ROWS ||
        !valid_encoding(query_encoding) || !valid_encoding(key_encoding) || !valid_encoding(out)) return -1;
    size_t count, bytes;
    if (multiply_size(ATTENTION_HEADS * ATTENTION_ROWS, ATTENTION_KEYS, &count) ||
        multiply_size(count, sizeof(uint16_t), &bytes)) return -1;
    uint16_t *stage = malloc(bytes);
    if (!stage) return -1;
#ifdef FIXED_PREFILL_QK_POISON_MUTATION
    memset(stage, 0x5a, bytes);
#else
    memset(stage, 0, bytes);
#endif
    const int rc = qk_backend(h, query, first, key, key_sum, query_encoding, key_encoding, out, stage);
    if (!rc)
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == 7
        memcpy(score, stage, bytes);
#else
        for (size_t head = 0; head < ATTENTION_HEADS; ++head)
            for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
                const size_t visible = first + row + 1;
                const size_t at = (head * ATTENTION_ROWS + row) * ATTENTION_KEYS;
                memcpy(score + at, stage + at, visible * sizeof(*score));
#ifdef FIXED_PREFILL_ATTENTION_CAUSAL_MUTATION
                if (visible < ATTENTION_KEYS) score[at + visible] = 0;
#endif
            }
#endif
    free(stage);
    return rc;
}

int fixed_prefill_qk_postprocess(const uint16_t *qk, size_t rows, size_t first,
                                 const struct fixed_prefill_qk_postprocess_contract *contract,
                                 uint16_t *score) {
    if (!qk || !contract || !score || rows != ATTENTION_ROWS || first % ATTENTION_ROWS ||
        first > ATTENTION_KEYS - ATTENTION_ROWS || !valid_encoding(contract->qk) ||
        !valid_encoding(contract->attention_scale) || !valid_encoding(contract->scaled_qk) ||
        !valid_encoding(contract->scaled_qk_nfc) || !valid_encoding(contract->mask) ||
        !valid_encoding(contract->mask_nfc) || !valid_encoding(contract->masked_qk) ||
        !valid_encoding(contract->masked_qk_ncf)) return -1;
    int64_t scaled_multiplier, mask_multiplier;
    int mix_shift;
    if (mix_add_parameters(contract->scaled_qk_nfc, contract->mask_nfc,
                           contract->masked_qk, &scaled_multiplier,
                           &mask_multiplier, &mix_shift)) return -1;
    size_t count, bytes;
    if (multiply_size(ATTENTION_HEADS * rows, ATTENTION_KEYS, &count) ||
        multiply_size(count, sizeof(uint16_t), &bytes)) return -1;
    uint16_t *scaled_ncf = calloc(count, sizeof(*scaled_ncf));
    uint16_t *scaled_nfc = calloc(count, sizeof(*scaled_nfc));
    uint16_t *masked_nfc = calloc(count, sizeof(*masked_nfc));
    uint16_t *stage = malloc(bytes);
    if (!scaled_ncf || !scaled_nfc || !masked_nfc || !stage) {
        free(stage); free(masked_nfc); free(scaled_nfc); free(scaled_ncf);
        return -1;
    }
#ifndef FIXED_PREFILL_ATTENTION_SCALE_MUTATION
    const double scale = ((double)contract->attention_scale_code + contract->attention_scale.offset) *
                         contract->attention_scale.scale;
#endif
    const uint16_t mask = requantize(0.0, contract->mask);
    const uint16_t mask_nfc = requantize(((double)mask + contract->mask.offset) * contract->mask.scale,
                                         contract->mask_nfc);
    for (size_t head = 0; head < ATTENTION_HEADS; ++head)
        for (size_t row = 0; row < rows; ++row) {
            const size_t visible = first + row + 1;
            for (size_t col = 0; col < visible; ++col) {
                const size_t ncf = (head * rows + row) * ATTENTION_KEYS + col;
                const double real = ((double)qk[ncf] + contract->qk.offset) * contract->qk.scale;
#ifdef FIXED_PREFILL_ATTENTION_SCALE_MUTATION
                scaled_ncf[ncf] = requantize(real, contract->scaled_qk);
#else
                scaled_ncf[ncf] = requantize(real * scale, contract->scaled_qk);
#endif
            }
        }
    for (size_t head = 0; head < ATTENTION_HEADS; ++head)
        for (size_t row = 0; row < rows; ++row) {
            const size_t visible = first + row + 1;
            for (size_t col = 0; col < visible; ++col) {
                const size_t ncf = (head * rows + row) * ATTENTION_KEYS + col;
                const double real = ((double)scaled_ncf[ncf] + contract->scaled_qk.offset) *
                                    contract->scaled_qk.scale;
#ifdef FIXED_PREFILL_ATTENTION_REORDER_MUTATION
                scaled_nfc[ncf] = requantize(real, contract->scaled_qk_nfc);
#else
                const size_t nfc = (head * ATTENTION_KEYS + col) * rows + row;
                scaled_nfc[nfc] = requantize(real, contract->scaled_qk_nfc);
#endif
            }
        }
    for (size_t head = 0; head < ATTENTION_HEADS; ++head)
        for (size_t row = 0; row < rows; ++row) {
            const size_t visible = first + row + 1;
            for (size_t col = 0; col < visible; ++col) {
                const size_t nfc = (head * ATTENTION_KEYS + col) * rows + row;
                masked_nfc[nfc] = mix_add_code(scaled_nfc[nfc], contract->scaled_qk_nfc,
                                               scaled_multiplier, mask_nfc, contract->mask_nfc,
                                               mask_multiplier, mix_shift, contract->masked_qk);
            }
        }
    for (size_t head = 0; head < ATTENTION_HEADS; ++head)
        for (size_t row = 0; row < rows; ++row) {
            const size_t visible = first + row + 1;
            for (size_t col = 0; col < visible; ++col) {
                const size_t ncf = (head * rows + row) * ATTENTION_KEYS + col;
                const size_t nfc = (head * ATTENTION_KEYS + col) * rows + row;
                const double real = ((double)masked_nfc[nfc] + contract->masked_qk.offset) *
                                    contract->masked_qk.scale;
                stage[ncf] = requantize(real, contract->masked_qk_ncf);
            }
        }
    for (size_t head = 0; head < ATTENTION_HEADS; ++head)
        for (size_t row = 0; row < rows; ++row) {
            const size_t visible = first + row + 1;
            const size_t at = (head * rows + row) * ATTENTION_KEYS;
            memcpy(score + at, stage + at, visible * sizeof(*score));
        }
    free(stage); free(masked_nfc); free(scaled_nfc); free(scaled_ncf);
    return 0;
}

int fixed_prefill_hmx_av(struct fixed_prefill_hmx *h, const uint16_t *probability,
                         size_t rows, size_t first, const uint8_t *value,
                         struct fixed_encoding probability_encoding,
                         struct fixed_encoding value_encoding, struct fixed_encoding out,
                         uint16_t *attention) {
    if (!h || !h->locked || !probability || !value || !attention || rows != ATTENTION_ROWS ||
        first % ATTENTION_ROWS || first > ATTENTION_KEYS - ATTENTION_ROWS ||
        !valid_encoding(probability_encoding) || !valid_encoding(value_encoding) ||
        !valid_encoding(out)) return -1;
    size_t count, bytes;
    if (multiply_size(ATTENTION_ROWS, ATTENTION_HIDDEN, &count) ||
        multiply_size(count, sizeof(uint16_t), &bytes)) return -1;
    uint16_t *stage = malloc(bytes);
    if (!stage) return -1;
    const int rc = av_backend(h, probability, first, value, probability_encoding,
                              value_encoding, out, stage);
    if (!rc) memcpy(attention, stage, bytes);
    free(stage);
    return rc;
}

const int32_t *fixed_prefill_hmx_row_sums(const struct fixed_prefill_hmx *h, int op) {
    return h && op >= 0 && op < FIXED_PREFILL_OPS ? h->op[op].row_sums : NULL;
}

int fixed_prefill_hmx_width(const struct fixed_prefill_hmx *h, int op) {
    return h && op >= 0 && op < FIXED_PREFILL_OPS ? h->op[op].width : 0;
}

int fixed_prefill_hmx_outputs(const struct fixed_prefill_hmx *h, int op) {
    return h && op >= 0 && op < FIXED_PREFILL_OPS ? h->op[op].outputs : 0;
}
