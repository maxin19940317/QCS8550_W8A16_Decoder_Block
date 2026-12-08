// The activation is split as a = lo + 256 * hu - 32768 into two u8 planes. Each 32-output tile and
// plane runs over the full K in the INT32 accumulator before one readback: k <= 4864 and |w| <= 127
// give |sum| <= 4864 * 127 * 255 < 2^31. VTCM is accessed with whole HVX vectors only.
#include "linear_hmx.h"
#include "linear_hvx.h"
#include <HAP_compute_res.h>
#include <HAP_power.h>
#include <hexagon_types.h>
#include <hexkl_micro.h>
#include <hvx_hexagon_protos.h>
#include <stdlib.h>
#include <string.h>

enum { ROWS = DECODER_HMX_ROWS, TILE = 32, ACT_TILE = ROWS * TILE, WEIGHT_TILE = TILE * TILE, RESULT_BYTES = ROWS * TILE * 4 };
enum { LO_AT = 0, HI_AT = LO_AT + DECODER_HMX_MAX_K / TILE * ACT_TILE, WEIGHT_AT = HI_AT + DECODER_HMX_MAX_K / TILE * ACT_TILE,
       RESULT_AT = WEIGHT_AT + DECODER_HMX_MAX_K / TILE * WEIGHT_TILE, CONFIG_AT = RESULT_AT + 2 * RESULT_BYTES };
enum { ACQUIRE_TIMEOUT_US = 100000 };

struct decoder_hmx {
    unsigned context;
    uint8_t *vtcm;
    int powered;
    struct {
        uint8_t *tiles;   // HMX weight tiles in (output tile, K tile) order
        int32_t *w_sum;   // full-K sum of every output row
        int width, count;
    } op[DECODER_HMX_MAX_OPS];
    int64_t *sum;
};

// HAP_power_set identifies the client by `context`; the session pointer is that identity.
static int power(void *context, int on) {
    HAP_power_request_t request;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_HMX;
    request.hmx.power_up = on;
    return HAP_power_set(context, &request);
}

// Transposes [n][k] to the [k][n] source HexKL expects, one 32-output tile at a time, and lays it out.
static int prepare(struct decoder_hmx *h, int op, const int8_t *w, int width, int count) {
    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    h->op[op].width = width;
    h->op[op].count = count;
    h->op[op].tiles = memalign(2048, (size_t)count * width);
    h->op[op].w_sum = memalign(128, (size_t)count * sizeof(int32_t));
    int8_t *column = memalign(128, chunk);
    int rc = h->op[op].tiles && h->op[op].w_sum && column ? 0 : -1;
    for (int c = 0; !rc && c < count / TILE; ++c) {
        for (int n = 0; n < TILE; ++n) {
            const int8_t *row = w + (size_t)(c * TILE + n) * width;
            int32_t sum = 0;
            for (int k = 0; k < width; ++k) {
                column[(size_t)k * TILE + n] = row[k];
                sum += row[k];
            }
            h->op[op].w_sum[c * TILE + n] = sum;
        }
        for (int g = 0; !rc && g < width / TILE; ++g)
            rc = hexkl_micro_hmx_rm_to_wh_i8(h->op[op].tiles, c * chunk + (size_t)g * WEIGHT_TILE, column, g, 0, TILE);
    }
    free(column);
    return rc;
}

void decoder_hmx_destroy(struct decoder_hmx *h) {
    if (!h) return;
    if (h->context) HAP_compute_res_release(h->context);
    if (h->powered) power(h, 0);
    for (int i = 0; i < DECODER_HMX_MAX_OPS; ++i) {
        free(h->op[i].w_sum);
        free(h->op[i].tiles);
    }
    free(h->sum);
    free(h);
}

int decoder_hmx_create(const int8_t *const *w, const int *width, const int *count, int ops, struct decoder_hmx **out) {
    if (ops <= 0 || ops > DECODER_HMX_MAX_OPS) return -1;
    struct decoder_hmx *h = calloc(1, sizeof(*h));
    if (!h) return -1;
    h->sum = memalign(128, (size_t)ROWS * DECODER_HMX_MAX_N * sizeof(int64_t));
    if (!h->sum) goto failed;
    for (int i = 0; i < ops; ++i) {
        if (width[i] > DECODER_HMX_MAX_K || width[i] % 128 || count[i] > DECODER_HMX_MAX_N || count[i] % TILE) goto failed;
        if (prepare(h, i, w[i], width[i], count[i])) goto failed;
    }
    if (power(h, 1)) goto failed;
    h->powered = 1;
    compute_res_attr_t attr;
    if (HAP_compute_res_attr_init(&attr) ||
        HAP_compute_res_attr_set_vtcm_param(&attr, CONFIG_AT + hexkl_micro_hmx_config_size(), 1) ||
        HAP_compute_res_attr_set_hmx_param(&attr, 1))
        goto failed;
    h->context = HAP_compute_res_acquire(&attr, ACQUIRE_TIMEOUT_US);
    if (!h->context) goto failed;
    h->vtcm = HAP_compute_res_attr_get_vtcm_ptr(&attr);
    if (!h->vtcm) goto failed;
    *out = h;
    return 0;
failed:
    decoder_hmx_destroy(h);
    return -1;
}

int decoder_hmx_lock(struct decoder_hmx *h) {
    if (HAP_compute_res_hmx_lock(h->context)) return -1;
    if (hexkl_micro_hmx_setup_acc_read_int32(h->vtcm, CONFIG_AT)) {
        HAP_compute_res_hmx_unlock(h->context);
        return -1;
    }
    return 0;
}

void decoder_hmx_unlock(struct decoder_hmx *h) { HAP_compute_res_hmx_unlock(h->context); }

// v[j] holds 128 bytes of token j (32 bytes for each of 4 K tiles); transposed into 4 rows of those tiles.
static void store_rows(uint8_t *to, const HVX_Vector v[4]) {
    const HVX_VectorPair ab = Q6_W_vshuff_VVR(v[1], v[0], 32), cd = Q6_W_vshuff_VVR(v[3], v[2], 32);
    const HVX_VectorPair even = Q6_W_vshuff_VVR(Q6_V_lo_W(cd), Q6_V_lo_W(ab), 64);
    const HVX_VectorPair odd = Q6_W_vshuff_VVR(Q6_V_hi_W(cd), Q6_V_hi_W(ab), 64);
    *(HVX_Vector *)(to) = Q6_V_lo_W(even);
    *(HVX_Vector *)(to + ACT_TILE) = Q6_V_lo_W(odd);
    *(HVX_Vector *)(to + 2 * ACT_TILE) = Q6_V_hi_W(even);
    *(HVX_Vector *)(to + 3 * ACT_TILE) = Q6_V_hi_W(odd);
}

// Writes rows 0 .. ceil4(t) only: stale rows reach unread outputs, and any u8 stays within the bound.
static void load_activation(uint8_t *vtcm, const int16_t *aq, int k, int t) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x00FF00FF), flip = Q6_V_vsplat_R((int)0x80808080u);
    for (int r = 0; r < t; r += 4)
        for (int block = 0; block < k / 128; ++block) {
            HVX_Vector lo[4], hu[4];
            for (int j = 0; j < 4; ++j) {
                if (r + j >= t) {
                    lo[j] = hu[j] = Q6_V_vzero();
                    continue;
                }
                const HVX_Vector *a = (const HVX_Vector *)(aq + (size_t)(r + j) * k) + 2 * block;
                const HVX_Vector a0 = a[0], a1 = a[1];
                lo[j] = Q6_Vub_vpack_VhVh_sat(Q6_V_vand_VV(a1, mask), Q6_V_vand_VV(a0, mask));
                hu[j] = Q6_V_vxor_VV(Q6_Vb_vpack_VhVh_sat(Q6_Vh_vasr_VhR(a1, 8), Q6_Vh_vasr_VhR(a0, 8)), flip);
            }
            const int at = 4 * block * ACT_TILE + r * TILE;
            store_rows(vtcm + LO_AT + at, lo);
            store_rows(vtcm + HI_AT + at, hu);
        }
}

// 32 outputs: S = L + 256 * (H - 128 * sum w), written as INT64. H - 128 * sum w stays in INT32.
static void merge_row(const HVX_Vector *low, const HVX_Vector *high, HVX_Vector w_sum, int64_t *s) {
    const HVX_Vector l = *low, h = Q6_Vw_vsub_VwVw(*high, Q6_Vw_vasl_VwR(w_sum, 7));
    const HVX_Vector shifted = Q6_Vw_vasl_VwR(h, 8), sum = Q6_Vw_vadd_VwVw(l, shifted);
    HVX_Vector top = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(l, 31), Q6_Vw_vasr_VwR(h, 24));
    top = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VuwVuw(shifted, sum), top, Q6_V_vsplat_R(1));
    const HVX_VectorPair out = Q6_W_vshuff_VVR(top, sum, -4);
    ((HVX_Vector *)s)[0] = Q6_V_lo_W(out);
    ((HVX_Vector *)s)[1] = Q6_V_hi_W(out);
}

const int64_t *decoder_hmx_dot(struct decoder_hmx *h, int op, const int16_t *aq, int tokens) {
    if (tokens <= 0 || tokens > ROWS || ((uintptr_t)aq & 127)) return NULL;
    const int k = h->op[op].width, n = h->op[op].count;
    const size_t chunk = (size_t)k / TILE * WEIGHT_TILE;
    uint8_t *vtcm = h->vtcm;
    load_activation(vtcm, aq, k, tokens);
    for (int c = 0; c < n / TILE; ++c) {
        const uint8_t *tiles = h->op[op].tiles + c * chunk;
        if (c + 1 < n / TILE) decoder_linear_prefetch(tiles + chunk, chunk);
        for (size_t i = 0; i < chunk / 128; ++i)
            ((HVX_Vector *)(vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)tiles)[i];
        for (int plane = 0; plane < 2; ++plane) {
            const int act = plane ? HI_AT : LO_AT;
            hexkl_micro_hmx_acc_clear_int32();
            for (int g = 0; g < k / TILE; ++g)
                if (hexkl_micro_hmx_mm_u8i8(vtcm, act + g * ACT_TILE, WEIGHT_AT + g * WEIGHT_TILE)) return NULL;
            if (hexkl_micro_hmx_acc_read_int32(vtcm, CONFIG_AT, RESULT_AT + plane * RESULT_BYTES)) return NULL;
        }
        const HVX_Vector sums = *(const HVX_Vector *)(h->op[op].w_sum + c * TILE);
        for (int row = 0; row < tokens; ++row)
            merge_row((const HVX_Vector *)(vtcm + RESULT_AT) + row,
                      (const HVX_Vector *)(vtcm + RESULT_AT + RESULT_BYTES) + row, sums,
                      h->sum + (size_t)row * n + c * TILE);
    }
    return h->sum;
}
