#include "fixed_prefill_hmx.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { TILE = 32, ALIGN = 128, MAX_WIDTH = 4864, MAX_OUTPUTS = 4864 };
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

#endif

const int32_t *fixed_prefill_hmx_row_sums(const struct fixed_prefill_hmx *h, int op) {
    return h && op >= 0 && op < FIXED_PREFILL_OPS ? h->op[op].row_sums : NULL;
}

int fixed_prefill_hmx_width(const struct fixed_prefill_hmx *h, int op) {
    return h && op >= 0 && op < FIXED_PREFILL_OPS ? h->op[op].width : 0;
}

int fixed_prefill_hmx_outputs(const struct fixed_prefill_hmx *h, int op) {
    return h && op >= 0 && op < FIXED_PREFILL_OPS ? h->op[op].outputs : 0;
}
