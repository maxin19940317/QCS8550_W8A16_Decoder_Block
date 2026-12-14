// The activation is split as a = lo + 256 * hu - 32768 into two u8 planes. Each 32-output tile and
// plane runs over the full K in the INT32 accumulator before one readback: k <= 4864 and |w| <= 127
// give |sum| <= 4864 * 127 * 255 < 2^31. VTCM is accessed with whole HVX vectors only.
#include "decoder_block.h"
#include "linear_hmx.h"
#include "linear_hvx.h"
#ifdef DECODER_BLOCK_T512_QK16_ENABLED
#include "kernels.h"
#endif
#include <HAP_compute_res.h>
#include <HAP_power.h>
#include <hexagon_types.h>
#include <hexkl_micro.h>
#include <hvx_hexagon_protos.h>
#include <stdlib.h>
#include <string.h>
#ifdef DECODER_BLOCK_T512_AV16_ENABLED
#include <math.h>
#endif
#ifdef DECODER_BLOCK_PROFILE
#include "HAP_perf.h"
#define HMX_MARK(field) do { const uint64_t now_ = HAP_perf_get_qtimer_count(); \
    ticks.field += now_ - mark; mark = now_; } while (0)
#else
#define HMX_MARK(field) ((void)0)
#endif

enum { ROWS = DECODER_HMX_ROWS, TILE = 32, ACT_TILE = ROWS * TILE, WEIGHT_TILE = TILE * TILE, RESULT_BYTES = ROWS * TILE * 4 };
enum { LO_AT = 0, HI_AT = LO_AT + DECODER_HMX_MAX_K / TILE * ACT_TILE, WEIGHT_AT = HI_AT + DECODER_HMX_MAX_K / TILE * ACT_TILE,
       RESULT_AT = WEIGHT_AT + DECODER_HMX_MAX_K / TILE * WEIGHT_TILE, CONFIG_AT = RESULT_AT + 2 * RESULT_BYTES };
enum { ACQUIRE_TIMEOUT_US = 100000 };

#ifdef DECODER_BLOCK_T512_QK16_ENABLED
enum {
    QK_HEAD = DECODER_BLOCK_HEAD, QK_HEADS = DECODER_BLOCK_HIDDEN / QK_HEAD,
    QK_GROUPS = DECODER_BLOCK_KV / QK_HEAD, QK_KEYS = DECODER_BLOCK_BATCH,
    QK_INNER = QK_HEAD / TILE, QK_PLANE_BYTES = QK_INNER * WEIGHT_TILE,
    QK_READ_AT = HI_AT + QK_INNER * ACT_TILE,
};
_Static_assert(QK_HEAD == 64 && ROWS == 64, "QK16 requires the 64-row, 64-wide layout");
_Static_assert(QK_READ_AT + 4 * RESULT_BYTES <= WEIGHT_AT, "QK16 readback overlaps weights");

struct decoder_qk16 {
    uint8_t packed[QK_GROUPS][QK_KEYS / TILE][2][QK_PLANE_BYTES] __attribute__((aligned(2048)));
    int8_t column[2][QK_HEAD * TILE] __attribute__((aligned(128)));
    float ks[QK_GROUPS][QK_KEYS] __attribute__((aligned(128)));
    int32_t ksum[QK_GROUPS][QK_KEYS] __attribute__((aligned(128)));
    int16_t aq[ROWS][QK_HEAD] __attribute__((aligned(128)));
    float qs[ROWS];
    int32_t qoffset[ROWS];
    float score[QK_HEADS][ROWS][QK_KEYS] __attribute__((aligned(128)));
#ifdef DECODER_BLOCK_T512_AV16_ENABLED
    int16_t value_codes[QK_KEYS][DECODER_BLOCK_KV] __attribute__((aligned(128)));
    float value_scales[QK_KEYS / TILE][DECODER_BLOCK_KV] __attribute__((aligned(128)));
#endif
#ifdef DECODER_BLOCK_T512_AV16_HMX
    uint8_t value_packed[QK_GROUPS][QK_KEYS / TILE][2][2][WEIGHT_TILE] __attribute__((aligned(2048)));
    uint16_t p16[QK_HEADS][ROWS][QK_KEYS] __attribute__((aligned(128)));
    float sums[QK_HEADS][ROWS];
#ifdef DECODER_BLOCK_T512_AV16_TIMING
    uint64_t av_ticks[DECODER_AV16_STAGES];
#endif
#endif
#ifdef DECODER_BLOCK_T512_QK16_AB
    uint64_t ticks[DECODER_HMX_QK_STAGES];
#endif
};
#endif

struct decoder_hmx {
    unsigned context;
    uint8_t *vtcm;
    int powered;
    struct {
        uint8_t *tiles;   // HMX weight tiles in (output tile, K tile) order
        int32_t *w_sum;   // full-K sum of every output row
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
        uint8_t *narrow_channel_safe; // per-output proof that the exact sum fits INT32
#endif
        int width, count;
#ifdef DECODER_BLOCK_T512_PROJECTION
        int narrow_safe;
#endif
    } op[DECODER_HMX_MAX_OPS];
    int64_t *sum;
    int32_t *sum32;
    int fits_int32;
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
    int64_t *ffn_tile_sum;
    int32_t *ffn_tile_sum32;
    int ffn_tile_ops[2], ffn_tile_tokens, ffn_tile_cursor, ffn_tile_active;
#endif
#ifdef DECODER_BLOCK_T512_QK16_ENABLED
    struct decoder_qk16 *qk;
#endif
#ifdef DECODER_BLOCK_PROFILE
    struct decoder_hmx_ticks last;
#endif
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
#ifdef DECODER_BLOCK_T512_PROJECTION
    h->op[op].narrow_safe = 1;
#endif
    h->op[op].tiles = memalign(2048, (size_t)count * width);
    h->op[op].w_sum = memalign(128, (size_t)count * sizeof(int32_t));
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
    h->op[op].narrow_channel_safe = malloc((size_t)count * sizeof(*h->op[op].narrow_channel_safe));
#endif
    int8_t *column = memalign(128, chunk);
    int rc = h->op[op].tiles && h->op[op].w_sum && column ? 0 : -1;
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
    if (!h->op[op].narrow_channel_safe) rc = -1;
#endif
    for (int c = 0; !rc && c < count / TILE; ++c) {
        for (int n = 0; n < TILE; ++n) {
            const int8_t *row = w + (size_t)(c * TILE + n) * width;
            int32_t sum = 0;
#ifdef DECODER_BLOCK_T512_PROJECTION
            int32_t abs_sum = 0;
#endif
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
            int64_t abs_sum_all = 0;
#endif
            for (int k = 0; k < width; ++k) {
                column[(size_t)k * TILE + n] = row[k];
                sum += row[k];
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
                abs_sum_all += abs(row[k]);
#endif
#ifdef DECODER_BLOCK_T512_PROJECTION
                abs_sum += abs(row[k]);
#endif
            }
            h->op[op].w_sum[c * TILE + n] = sum;
#ifdef DECODER_BLOCK_T512_PROJECTION
            // Active INT16 lanes include -32768. Bound the exact dot before using its low word.
            if (abs_sum > INT32_MAX / 32768) h->op[op].narrow_safe = 0;
#endif
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
            h->op[op].narrow_channel_safe[c * TILE + n] =
                abs_sum_all <= (int64_t)(INT32_MAX / 32768);
#endif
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
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
        free(h->op[i].narrow_channel_safe);
#endif
        free(h->op[i].w_sum);
        free(h->op[i].tiles);
    }
#ifdef DECODER_BLOCK_T512_QK16_ENABLED
    free(h->qk);
#endif
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
    free(h->ffn_tile_sum32);
    free(h->ffn_tile_sum);
#endif
    free(h->sum32);
    free(h->sum);
    free(h);
}

int decoder_hmx_create(const int8_t *const *w, const int *width, const int *count, int ops, struct decoder_hmx **out) {
    if (ops <= 0 || ops > DECODER_HMX_MAX_OPS) return -1;
    struct decoder_hmx *h = calloc(1, sizeof(*h));
    if (!h) return -1;
    h->sum = memalign(128, (size_t)ROWS * DECODER_HMX_MAX_N * sizeof(int64_t));
    h->sum32 = memalign(128, (size_t)ROWS * DECODER_HMX_MAX_N * sizeof(int32_t));
    if (!h->sum || !h->sum32) goto failed;
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
    h->ffn_tile_sum = memalign(128, (size_t)2 * ROWS * TILE * sizeof(int64_t));
    h->ffn_tile_sum32 = memalign(128, (size_t)2 * ROWS * TILE * sizeof(int32_t));
    if (!h->ffn_tile_sum || !h->ffn_tile_sum32) goto failed;
#endif
#ifdef DECODER_BLOCK_T512_QK16_ENABLED
    h->qk = memalign(2048, sizeof(*h->qk));
    if (!h->qk) goto failed;
#ifdef DECODER_BLOCK_T512_AV16_HMX
    memset(h->qk->p16, 0, sizeof(h->qk->p16));
#endif
#endif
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

// 32 outputs: S = L + 256 * (H - 128 * sum w), written as INT64 and as an INT32 plane. Returns one in the
// lanes whose high word is not the sign extension of the low word, so the caller can refuse the plane.
static HVX_Vector merge_row(const HVX_Vector *low, const HVX_Vector *high, HVX_Vector w_sum, int64_t *s,
                            int32_t *s32) {
    const HVX_Vector l = *low, h = Q6_Vw_vsub_VwVw(*high, Q6_Vw_vasl_VwR(w_sum, 7));
    const HVX_Vector shifted = Q6_Vw_vasl_VwR(h, 8), sum = Q6_Vw_vadd_VwVw(l, shifted);
    HVX_Vector top = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(l, 31), Q6_Vw_vasr_VwR(h, 24));
    top = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VuwVuw(shifted, sum), top, Q6_V_vsplat_R(1));
    const HVX_VectorPair out = Q6_W_vshuff_VVR(top, sum, -4);
    ((HVX_Vector *)s)[0] = Q6_V_lo_W(out);
    ((HVX_Vector *)s)[1] = Q6_V_hi_W(out);
    *(HVX_Vector *)s32 = sum;
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(top, Q6_Vw_vasr_VwR(sum, 31)), Q6_V_vzero(), Q6_V_vsplat_R(1));
}

int decoder_hmx_dot(struct decoder_hmx *h, int op, const int16_t *aq, int tokens, unsigned options,
                    const int64_t **sum) {
    if (tokens <= 0 || tokens > ROWS || ((uintptr_t)aq & 127)) return -1;
    const int k = h->op[op].width, n = h->op[op].count;
    const size_t chunk = (size_t)k / TILE * WEIGHT_TILE;
    uint8_t *vtcm = h->vtcm;
    HVX_Vector mismatch = Q6_V_vzero();
    h->fits_int32 = 0;
#ifdef DECODER_BLOCK_T512_PROJECTION
    const int narrow = (options & DECODER_HMX_NARROW) && h->op[op].narrow_safe;
#else
    (void)options;
#endif
#ifdef DECODER_BLOCK_PROFILE
    struct decoder_hmx_ticks ticks = {0, 0, 0, 0, 0};
    uint64_t mark = HAP_perf_get_qtimer_count();
#endif
#ifdef DECODER_BLOCK_T512_PROJECTION
    if (!(options & DECODER_HMX_REUSE_PACK))
#endif
        load_activation(vtcm, aq, k, tokens);
    HMX_MARK(pack);
    for (int c = 0; c < n / TILE; ++c) {
        const uint8_t *tiles = h->op[op].tiles + c * chunk;
        if (c + 1 < n / TILE) decoder_linear_prefetch(tiles + chunk, chunk);
        for (size_t i = 0; i < chunk / 128; ++i)
            ((HVX_Vector *)(vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)tiles)[i];
        HMX_MARK(move);
        for (int plane = 0; plane < 2; ++plane) {
            const int act = plane ? HI_AT : LO_AT;
            hexkl_micro_hmx_acc_clear_int32();
            HMX_MARK(clear);
            for (int g = 0; g < k / TILE; ++g)
                if (hexkl_micro_hmx_mm_u8i8(vtcm, act + g * ACT_TILE, WEIGHT_AT + g * WEIGHT_TILE)) return -1;
            HMX_MARK(hmx);
            if (hexkl_micro_hmx_acc_read_int32(vtcm, CONFIG_AT, RESULT_AT + plane * RESULT_BYTES)) return -1;
            HMX_MARK(readback);
        }
        const HVX_Vector sums = *(const HVX_Vector *)(h->op[op].w_sum + c * TILE);
#ifdef DECODER_BLOCK_T512_PROJECTION
        if (narrow) {
            const HVX_Vector correction = Q6_Vw_vasl_VwR(sums, 7);
            for (int row = 0; row < tokens; ++row) {
                const HVX_Vector lo = ((const HVX_Vector *)(vtcm + RESULT_AT))[row];
                const HVX_Vector hi = ((const HVX_Vector *)(vtcm + RESULT_AT + RESULT_BYTES))[row];
                const HVX_Vector centered = Q6_Vw_vsub_VwVw(hi, correction);
                *(HVX_Vector *)(h->sum32 + (size_t)row * n + c * TILE) =
                    Q6_Vw_vadd_VwVw(lo, Q6_Vw_vasl_VwR(centered, 8));
            }
            HMX_MARK(readback);
            continue;
        }
#endif
        for (int row = 0; row < tokens; ++row)
            mismatch = Q6_V_vor_VV(mismatch, merge_row(
                (const HVX_Vector *)(vtcm + RESULT_AT) + row,
                (const HVX_Vector *)(vtcm + RESULT_AT + RESULT_BYTES) + row, sums,
                h->sum + (size_t)row * n + c * TILE, h->sum32 + (size_t)row * n + c * TILE));
        HMX_MARK(readback);
    }
    int32_t probe[32] __attribute__((aligned(128)));
    *(HVX_Vector *)probe = mismatch;
    int any = 0;
    for (int i = 0; i < 32; i++) any |= probe[i];
    h->fits_int32 = !any;
#ifdef DECODER_BLOCK_PROFILE
    h->last = ticks;
#endif
#ifdef DECODER_BLOCK_T512_PROJECTION
    if (narrow) {
        h->fits_int32 = 1;
        *sum = NULL;
        return 0;
    }
#endif
    *sum = h->sum;
    return 0;
}

const int32_t *decoder_hmx_sums_int32(const struct decoder_hmx *h) { return h->fits_int32 ? h->sum32 : NULL; }

#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
int decoder_hmx_gate_up_begin(struct decoder_hmx *h, int gate_op, int up_op, const int16_t *aq, int tokens) {
    if (!h || !aq || h->ffn_tile_active || gate_op < 0 || up_op < 0 ||
        gate_op >= DECODER_HMX_MAX_OPS || up_op >= DECODER_HMX_MAX_OPS || gate_op == up_op ||
        tokens <= 0 || tokens > ROWS || ((uintptr_t)aq & 127) ||
        h->op[gate_op].width <= 0 || h->op[gate_op].count <= 0 ||
        h->op[gate_op].width != h->op[up_op].width ||
        h->op[gate_op].count != h->op[up_op].count || h->op[gate_op].count % TILE)
        return -1;
    h->ffn_tile_ops[0] = gate_op;
    h->ffn_tile_ops[1] = up_op;
    h->ffn_tile_tokens = tokens;
    h->ffn_tile_cursor = 0;
    h->ffn_tile_active = 1;
#ifdef DECODER_BLOCK_PROFILE
    memset(&h->last, 0, sizeof(h->last));
    uint64_t mark = HAP_perf_get_qtimer_count();
#endif
    load_activation(h->vtcm, aq, h->op[gate_op].width, tokens);
#ifdef DECODER_BLOCK_PROFILE
    h->last.pack = HAP_perf_get_qtimer_count() - mark;
#endif
    return 0;
}

int decoder_hmx_gate_up_next(struct decoder_hmx *h, int *output_offset, const int64_t **gate_sums,
                             const int64_t **up_sums, const int32_t **gate_sums32,
                             const int32_t **up_sums32, const uint8_t **gate_narrow_safe,
                             const uint8_t **up_narrow_safe) {
    if (!h || !h->ffn_tile_active || !output_offset || !gate_sums || !up_sums ||
        !gate_sums32 || !up_sums32 || !gate_narrow_safe || !up_narrow_safe) return -1;
    const int gate_op = h->ffn_tile_ops[0], up_op = h->ffn_tile_ops[1];
    const int width = h->op[gate_op].width, count = h->op[gate_op].count;
    if (h->ffn_tile_cursor >= count / TILE) return 1;
    const int tile = h->ffn_tile_cursor;
    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    uint8_t *vtcm = h->vtcm;
    int64_t *sum[2] = {h->ffn_tile_sum, h->ffn_tile_sum + (size_t)ROWS * TILE};
    int32_t *sum32[2] = {h->ffn_tile_sum32, h->ffn_tile_sum32 + (size_t)ROWS * TILE};
    const int op[2] = {gate_op, up_op};
#ifdef DECODER_BLOCK_PROFILE
    struct decoder_hmx_ticks ticks = {0, 0, 0, 0, 0};
    uint64_t mark = HAP_perf_get_qtimer_count();
#endif
    for (int pair = 0; pair < 2; ++pair) {
        const uint8_t *weights = h->op[op[pair]].tiles + (size_t)tile * chunk;
        if (tile + 1 < count / TILE) decoder_linear_prefetch(weights + chunk, chunk);
        for (size_t i = 0; i < chunk / 128; ++i)
            ((HVX_Vector *)(vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
        HMX_MARK(move);
        for (int plane = 0; plane < 2; ++plane) {
            const int act = plane ? HI_AT : LO_AT;
            hexkl_micro_hmx_acc_clear_int32();
            HMX_MARK(clear);
            for (int g = 0; g < width / TILE; ++g)
                if (hexkl_micro_hmx_mm_u8i8(vtcm, act + g * ACT_TILE, WEIGHT_AT + g * WEIGHT_TILE))
                    goto failed;
            HMX_MARK(hmx);
            if (hexkl_micro_hmx_acc_read_int32(vtcm, CONFIG_AT, RESULT_AT + plane * RESULT_BYTES))
                goto failed;
            HMX_MARK(readback);
        }
        const HVX_Vector weight_sum = *(const HVX_Vector *)(h->op[op[pair]].w_sum + tile * TILE);
        for (int row = 0; row < h->ffn_tile_tokens; ++row)
            (void)merge_row((const HVX_Vector *)(vtcm + RESULT_AT) + row,
                            (const HVX_Vector *)(vtcm + RESULT_AT + RESULT_BYTES) + row,
                            weight_sum, sum[pair] + (size_t)row * TILE,
                            sum32[pair] + (size_t)row * TILE);
    }
    *output_offset = tile * TILE;
    *gate_sums = sum[0];
    *up_sums = sum[1];
    *gate_sums32 = sum32[0];
    *up_sums32 = sum32[1];
    *gate_narrow_safe = h->op[gate_op].narrow_channel_safe + tile * TILE;
    *up_narrow_safe = h->op[up_op].narrow_channel_safe + tile * TILE;
    ++h->ffn_tile_cursor;
#ifdef DECODER_BLOCK_PROFILE
    h->last.move += ticks.move;
    h->last.clear += ticks.clear;
    h->last.hmx += ticks.hmx;
    h->last.readback += ticks.readback;
#endif
    return 0;

failed:
#ifdef DECODER_BLOCK_PROFILE
    h->last.move += ticks.move;
    h->last.clear += ticks.clear;
    h->last.hmx += ticks.hmx;
    h->last.readback += ticks.readback;
#endif
    return -1;
}

void decoder_hmx_gate_up_end(struct decoder_hmx *h) {
    if (!h) return;
    h->ffn_tile_active = 0;
    h->ffn_tile_tokens = 0;
    h->ffn_tile_cursor = 0;
}
#endif

#ifdef DECODER_BLOCK_T512_QK16_ENABLED
#ifdef DECODER_BLOCK_T512_AV16_ENABLED
#ifdef DECODER_BLOCK_T512_AV16_TIMING
#define AV16_MARK(field) do { const uint64_t now_ = HAP_perf_get_qtimer_count(); \
    s->av_ticks[field] += now_ - mark; mark = now_; } while (0)
void decoder_hmx_av16_reset_ticks(struct decoder_hmx *h) {
    memset(h->qk->av_ticks, 0, sizeof(h->qk->av_ticks));
}
const uint64_t *decoder_hmx_av16_ticks(const struct decoder_hmx *h) { return h->qk->av_ticks; }
#else
#define AV16_MARK(field) ((void)0)
#endif
int decoder_hmx_av16_values(struct decoder_hmx *h, const float *value, unsigned first,
                            const int16_t **codes, const float **scales) {
    if (!h || !value || !codes || !scales || first % ROWS || first > QK_KEYS - ROWS)
        return DECODER_BLOCK_ARGUMENT;
    struct decoder_qk16 *s = h->qk;
#ifdef DECODER_BLOCK_T512_AV16_TIMING
    uint64_t mark = HAP_perf_get_qtimer_count();
#endif
    for (unsigned panel = first / TILE; panel < (first + ROWS) / TILE; ++panel)
        for (int d = 0; d < DECODER_BLOCK_KV; ++d) {
            float peak = 0.0f;
            for (int p = 0; p < TILE; ++p) {
                const float v = value[(size_t)(panel * TILE + p) * DECODER_BLOCK_KV + d];
                if (!isfinite(v)) return DECODER_BLOCK_BLOCK_NUMERIC;
                if (fabsf(v) > peak) peak = fabsf(v);
            }
            const float scale = peak / 32767.0f;
            const float inverse = scale ? 1.0f / scale : 0.0f;
            s->value_scales[panel][d] = scale;
            for (int p = 0; p < TILE; ++p) {
                const float v = value[(size_t)(panel * TILE + p) * DECODER_BLOCK_KV + d];
                float q = scale ? (isfinite(inverse) ? v * inverse : v / scale) : 0.0f;
                if (q > 32767.0f) q = 32767.0f;
                if (q < -32767.0f) q = -32767.0f;
                s->value_codes[panel * TILE + p][d] = (int16_t)roundf(q);
            }
        }
    AV16_MARK(DECODER_AV16_V_QUANT);
#ifdef DECODER_BLOCK_T512_AV16_HMX
    for (int group = 0; group < QK_GROUPS; ++group)
        for (unsigned panel = first / TILE; panel < (first + ROWS) / TILE; ++panel)
            for (int tile = 0; tile < QK_HEAD / TILE; ++tile) {
                for (int p = 0; p < TILE; ++p)
                    for (int d = 0; d < TILE; ++d) {
                        const int16_t v = s->value_codes[panel * TILE + p][group * QK_HEAD + tile * TILE + d];
                        s->column[0][p * TILE + d] = ((uint16_t)v & 255) - 128;
                        s->column[1][p * TILE + d] = v >> 8;
                    }
                for (int plane = 0; plane < 2; ++plane)
                    if (hexkl_micro_hmx_rm_to_wh_i8(s->value_packed[group][panel][tile][plane], 0,
                                                   s->column[plane], 0, 0, TILE))
                        return DECODER_BLOCK_RESOURCE;
            }
#endif
    AV16_MARK(DECODER_AV16_V_PACK);
    *codes = s->value_codes[0];
    *scales = s->value_scales[0];
    return DECODER_BLOCK_OK;
}
#endif
static int qk16_keys(struct decoder_qk16 *s, const float *key, unsigned first) {
    for (int h = 0; h < QK_GROUPS; ++h)
        for (unsigned c = first / TILE; c < (first + ROWS) / TILE; ++c) {
            for (int n = 0; n < TILE; ++n) {
                const unsigned row = c * TILE + n;
                const float *k = key + (size_t)row * DECODER_BLOCK_KV + h * QK_HEAD;
                const uint32_t max = decoder_quant_amax(k, QK_HEAD);
                if (max == UINT32_MAX) return DECODER_BLOCK_BLOCK_NUMERIC;
                DECODER_BLOCK_QNT_VALUES(k, max, QK_HEAD, s->aq[0], &s->ks[h][row]);
                int32_t sum = 0;
                for (int d = 0; d < QK_HEAD; ++d) {
                    const int16_t v = s->aq[0][d];
                    sum += v;
                    s->column[0][d * TILE + n] = ((uint16_t)v & 255) - 128;
                    s->column[1][d * TILE + n] = v >> 8;
                }
                s->ksum[h][row] = sum;
            }
            for (int plane = 0; plane < 2; ++plane)
                for (int k = 0; k < QK_INNER; ++k)
                    if (hexkl_micro_hmx_rm_to_wh_i8(s->packed[h][c][plane], k * WEIGHT_TILE,
                                                   s->column[plane], k, 0, TILE))
                        return DECODER_BLOCK_RESOURCE;
        }
    return DECODER_BLOCK_OK;
}

// Place the first two 32-byte K tiles from four query rows into VTCM.
#ifdef DECODER_BLOCK_T512_AV16_ENABLED
static inline int32_t qk16_hsum(HVX_Vector v) {
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 4));
    return Q6_R_vextract_VR(v, 0);
}
#endif
static inline void qk16_store_rows(uint8_t *to, const HVX_Vector v[4]) {
    const HVX_VectorPair ab = Q6_W_vshuff_VVR(v[1], v[0], 32), cd = Q6_W_vshuff_VVR(v[3], v[2], 32);
    const HVX_VectorPair first = Q6_W_vshuff_VVR(Q6_V_lo_W(cd), Q6_V_lo_W(ab), 64);
    const HVX_VectorPair second = Q6_W_vshuff_VVR(Q6_V_hi_W(cd), Q6_V_hi_W(ab), 64);
    *(HVX_Vector *)to = Q6_V_lo_W(first);
    *(HVX_Vector *)(to + ACT_TILE) = Q6_V_lo_W(second);
}

static int qk16_queries(struct decoder_qk16 *s, uint8_t *vtcm, const float *query) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x00ff00ff), flip = Q6_V_vsplat_R((int)0x80808080);
    for (int r = 0; r < ROWS; r += 4) {
        HVX_Vector lo[4], hi[4];
        for (int j = 0; j < 4; ++j) {
            const int row = r + j;
            const float *q = query + (size_t)row * DECODER_BLOCK_HIDDEN;
            const uint32_t max = decoder_quant_amax(q, QK_HEAD);
            if (max == UINT32_MAX) return DECODER_BLOCK_BLOCK_NUMERIC;
            DECODER_BLOCK_QNT_VALUES(q, max, QK_HEAD, s->aq[row], &s->qs[row]);
            const HVX_Vector a = *(const HVX_Vector *)s->aq[row];
            const HVX_Vector l = Q6_V_vand_VV(a, mask);
            const HVX_Vector h = Q6_Vh_vasr_VhR(a, 8);
            lo[j] = Q6_Vub_vpack_VhVh_sat(l, l);
            hi[j] = Q6_V_vxor_VV(Q6_Vb_vpack_VhVh_sat(h, h), flip);
#ifdef DECODER_BLOCK_T512_AV16_ENABLED
            const HVX_Vector ones = Q6_V_vsplat_R(0x01010101);
            const HVX_Vector low_sum = Q6_Vw_vrmpy_VubVb(lo[j], ones);
            const HVX_Vector high_sum = Q6_Vw_vrmpy_VubVb(hi[j], ones);
            s->qoffset[row] = 64 * qk16_hsum(Q6_Vw_vadd_VwVw(
                low_sum, Q6_Vw_vasl_VwR(high_sum, 8)));
#else
            int32_t total = 0;
            for (int d = 0; d < QK_HEAD; ++d) total += s->aq[row][d] + 32768;
            s->qoffset[row] = 128 * total;
#endif
        }
        qk16_store_rows(vtcm + LO_AT + r * TILE, lo);
        qk16_store_rows(vtcm + HI_AT + r * TILE, hi);
    }
    return DECODER_BLOCK_OK;
}

static int qk16_planes(uint8_t *vtcm, const uint8_t *weights, int inner) {
    const int plane_bytes = inner * WEIGHT_TILE;
    for (int i = 0; i < 2 * plane_bytes / 128; ++i)
        ((HVX_Vector *)(vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
    for (int q = 0; q < 2; ++q)
        for (int k = 0; k < 2; ++k) {
            const int a = q ? HI_AT : LO_AT;
            const int w = WEIGHT_AT + k * plane_bytes;
            const int read = QK_READ_AT + (2 * q + k) * RESULT_BYTES;
            hexkl_micro_hmx_acc_clear_int32();
            for (int d = 0; d < inner; ++d)
                if (hexkl_micro_hmx_mm_u8i8(vtcm, a + d * ACT_TILE, w + d * WEIGHT_TILE))
                    return DECODER_BLOCK_RESOURCE;
            if (hexkl_micro_hmx_acc_read_int32(vtcm, CONFIG_AT, read)) return DECODER_BLOCK_RESOURCE;
            (void)*(volatile const HVX_Vector *)(vtcm + read);
        }
    return DECODER_BLOCK_OK;
}

// q = qlo + 256*qhi - 32768; k = klo + 256*khi + 128.
// Form low + 32768*wide. Both integer terms fit INT32 independently; the full dot need not.
static void qk16_restore(struct decoder_qk16 *s, const uint8_t *vtcm, int head, int group, unsigned col) {
    const HVX_Vector *p0 = (const HVX_Vector *)(vtcm + QK_READ_AT);
    const HVX_Vector *p1 = p0 + ROWS, *p2 = p1 + ROWS, *p3 = p2 + ROWS;
    const HVX_Vector keysum = *(const HVX_Vector *)(s->ksum[group] + col);
    const HVX_Vector keyscale = *(const HVX_Vector *)(s->ks[group] + col);
    const HVX_Vector wide_scale = Q6_V_vsplat_R(0x47000000), zero = Q6_V_vzero(); // 32768.0f
    for (int r = 0; r < ROWS; ++r) {
        const HVX_Vector cross = Q6_Vw_vadd_VwVw(p1[r], p2[r]);
        const HVX_Vector low = Q6_Vw_vadd_VwVw(p0[r],
            Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(cross, 8), Q6_V_vsplat_R(s->qoffset[r])));
        const HVX_Vector wide = Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(p3[r], 1), keysum);
        const HVX_Vector wide_product = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(wide), wide_scale);
        const HVX_Vector dot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            wide_product, Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vw(low), zero)));
        const float scale = s->qs[r] * 0.125f;
        int bits;
        memcpy(&bits, &scale, sizeof(bits));
        const HVX_Vector scales = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(keyscale, Q6_V_vsplat_R(bits)));
        *(HVX_Vector *)(s->score[head][r] + col) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dot, scales));
    }
}

#ifdef DECODER_BLOCK_T512_QK16_AB
#define QK_MARK(field) do { const uint64_t now = HAP_perf_get_qtimer_count(); \
    s->ticks[field] += now - mark; mark = now; } while (0)
#else
#define QK_MARK(field) ((void)0)
#endif

int decoder_hmx_qk16(struct decoder_hmx *h, const float *query, const float *key, unsigned first,
                     float **scores) {
    if (first % ROWS || first > QK_KEYS - ROWS) return DECODER_BLOCK_ARGUMENT;
    struct decoder_qk16 *s = h->qk;
#ifdef DECODER_BLOCK_T512_QK16_AB
    memset(s->ticks, 0, sizeof(s->ticks));
    uint64_t mark = HAP_perf_get_qtimer_count();
#endif
    int rc = qk16_keys(s, key, first);
    if (rc) return rc;
    QK_MARK(DECODER_HMX_QK_KEY);
    for (int head = 0; head < QK_HEADS; ++head) {
        const int group = head / (QK_HEADS / QK_GROUPS);
        rc = qk16_queries(s, h->vtcm, query + head * QK_HEAD);
        if (rc) return rc;
        QK_MARK(DECODER_HMX_QK_QUERY);
        for (unsigned c = 0; c < (first + ROWS) / TILE; ++c) {
            rc = qk16_planes(h->vtcm, s->packed[group][c][0], QK_INNER);
            if (rc) return rc;
            QK_MARK(DECODER_HMX_QK_CORE);
            qk16_restore(s, h->vtcm, head, group, c * TILE);
            QK_MARK(DECODER_HMX_QK_RESTORE);
        }
    }
    *scores = s->score[0][0];
    return DECODER_BLOCK_OK;
}
#ifdef DECODER_BLOCK_T512_AV16_HMX
float *decoder_hmx_av16_sums(struct decoder_hmx *h) { return h->qk->sums[0]; }
uint16_t *decoder_hmx_av16_probability(struct decoder_hmx *h) { return h->qk->p16[0][0]; }

static int av16_probability(struct decoder_qk16 *s, uint8_t *vtcm, int head, unsigned first,
                            unsigned panel) {
    const HVX_Vector zero = Q6_V_vzero(), ones = Q6_V_vsplat_R(0x01010101);
    const HVX_Vector mask = Q6_V_vsplat_R(0x00ff00ff);
    const HVX_VectorPred first32 = Q6_Q_vsetq_R(32);
    for (unsigned row = 0; row < ROWS; row += 4) {
        HVX_Vector lo[4], hi[4];
        for (int j = 0; j < 4; ++j) {
            if (panel * TILE + TILE > first + row + (unsigned)j + 1) {
                lo[j] = hi[j] = zero;
                s->qoffset[row + j] = 0;
                continue;
            }
            HVX_Vector v = *(const HVX_Vector *)(s->p16[head][row + j] + (panel & ~1u) * TILE);
            if (panel & 1u) v = Q6_V_vror_VR(v, 64);
            const HVX_Vector low = Q6_V_vand_VV(v, mask);
            const HVX_Vector high = Q6_Vuh_vlsr_VuhR(v, 8);
            lo[j] = Q6_Vub_vpack_VhVh_sat(low, low);
            hi[j] = Q6_Vub_vpack_VhVh_sat(high, high);
            const HVX_Vector l = Q6_V_vmux_QVV(first32, lo[j], zero);
            const HVX_Vector h = Q6_V_vmux_QVV(first32, hi[j], zero);
            const HVX_Vector low_sum = Q6_Vw_vrmpy_VubVb(l, ones);
            const HVX_Vector high_sum = Q6_Vw_vrmpy_VubVb(h, ones);
            s->qoffset[row + j] = 128 * qk16_hsum(Q6_Vw_vadd_VwVw(
                low_sum, Q6_Vw_vasl_VwR(high_sum, 8)));
        }
        const HVX_VectorPair ab0 = Q6_W_vshuff_VVR(lo[1], lo[0], 32);
        const HVX_VectorPair cd0 = Q6_W_vshuff_VVR(lo[3], lo[2], 32);
        const HVX_VectorPair ab1 = Q6_W_vshuff_VVR(hi[1], hi[0], 32);
        const HVX_VectorPair cd1 = Q6_W_vshuff_VVR(hi[3], hi[2], 32);
        *(HVX_Vector *)(vtcm + LO_AT + row * TILE) =
            Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(cd0), Q6_V_lo_W(ab0), 64));
        *(HVX_Vector *)(vtcm + HI_AT + row * TILE) =
            Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(cd1), Q6_V_lo_W(ab1), 64));
    }
    return DECODER_BLOCK_OK;
}

static void av16_restore(struct decoder_qk16 *s, const uint8_t *vtcm, float *attention,
                         int head, int group, unsigned first, unsigned panel, int tile) {
    const HVX_Vector *p0 = (const HVX_Vector *)(vtcm + QK_READ_AT);
    const HVX_Vector *p1 = p0 + ROWS, *p2 = p1 + ROWS, *p3 = p2 + ROWS;
    const HVX_Vector scale = *(const HVX_Vector *)(s->value_scales[panel] + group * QK_HEAD + tile * TILE);
    const HVX_Vector denominator = Q6_V_vsplat_R(0x37800080); // 1 / 65535
    const HVX_Vector scaled = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scale, denominator));
    const HVX_Vector wide_scale = Q6_V_vsplat_R(0x47000000), zero = Q6_V_vzero();
    for (int row = 0; row < ROWS; ++row) {
        if (panel * TILE + TILE > first + (unsigned)row + 1) continue;
        const HVX_Vector cross = Q6_Vw_vadd_VwVw(p1[row], p2[row]);
        const HVX_Vector low = Q6_Vw_vadd_VwVw(p0[row],
            Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(cross, 8), Q6_V_vsplat_R(s->qoffset[row])));
        const HVX_Vector wide = Q6_Vw_vasl_VwR(p3[row], 1);
        const HVX_Vector dot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(wide), wide_scale),
            Q6_Vqf32_vadd_VsfVsf(Q6_Vsf_equals_Vw(low), zero)));
        HVX_Vector *out = (HVX_Vector *)(attention + (size_t)row * DECODER_BLOCK_HIDDEN +
                                          head * QK_HEAD + tile * TILE);
        const HVX_Vector value = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dot, scaled));
        *out = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(*out, value));
    }
}

int decoder_hmx_av16_prefix(struct decoder_hmx *h, unsigned first, float *attention) {
    if (!h || !attention || first % ROWS || first > QK_KEYS - ROWS)
        return DECODER_BLOCK_ARGUMENT;
    struct decoder_qk16 *s = h->qk;
    for (int head = 0; head < QK_HEADS; ++head) {
        const int group = head / (QK_HEADS / QK_GROUPS);
        for (int row = 0; row < ROWS; ++row) {
            HVX_Vector *out = (HVX_Vector *)(attention + (size_t)row * DECODER_BLOCK_HIDDEN + head * QK_HEAD);
            out[0] = out[1] = Q6_V_vzero();
        }
        for (unsigned panel = 0; panel < (first + ROWS) / TILE; ++panel) {
#ifdef DECODER_BLOCK_T512_AV16_TIMING
            uint64_t mark = HAP_perf_get_qtimer_count();
#endif
            int rc = av16_probability(s, h->vtcm, head, first, panel);
            if (rc) return rc;
            AV16_MARK(DECODER_AV16_P_PACK);
            for (int tile = 0; tile < QK_HEAD / TILE; ++tile) {
                rc = qk16_planes(h->vtcm, s->value_packed[group][panel][tile][0], 1);
                if (rc) return rc;
                AV16_MARK(DECODER_AV16_HMX);
                av16_restore(s, h->vtcm, attention, head, group, first, panel, tile);
                AV16_MARK(DECODER_AV16_RESTORE);
            }
        }
    }
    return DECODER_BLOCK_OK;
}

int decoder_hmx_av16(struct decoder_hmx *h, unsigned first, const float *value, float *attention) {
    if (!value) return DECODER_BLOCK_ARGUMENT;
    int rc = decoder_hmx_av16_prefix(h, first, attention);
    if (rc) return rc;
    struct decoder_qk16 *s = h->qk;
    for (int head = 0; head < QK_HEADS; ++head) {
        const int group = head / (QK_HEADS / QK_GROUPS);
        for (unsigned row = 0; row < ROWS; ++row) {
#ifdef DECODER_BLOCK_T512_AV16_TIMING
            uint64_t mark = HAP_perf_get_qtimer_count();
#endif
            const unsigned n = first + row + 1, complete = n / TILE * TILE;
            float *out = attention + (size_t)row * DECODER_BLOCK_HIDDEN + head * QK_HEAD;
            const float *score = s->score[head][row];
            for (unsigned p = complete; p < n; ++p) {
                const float *v = value + (size_t)p * DECODER_BLOCK_KV + group * QK_HEAD;
                for (int d = 0; d < QK_HEAD; ++d) out[d] += score[p] * v[d];
            }
            AV16_MARK(DECODER_AV16_TAIL);
            const float sum = s->sums[head][row];
            if (!(sum > 0.0f) || !isfinite(sum)) return DECODER_BLOCK_BLOCK_NUMERIC;
            for (int d = 0; d < QK_HEAD; ++d) {
                out[d] /= sum;
                if (!isfinite(out[d])) return DECODER_BLOCK_BLOCK_NUMERIC;
            }
            AV16_MARK(DECODER_AV16_DIVIDE);
        }
    }
    return DECODER_BLOCK_OK;
}
#endif
#undef AV16_MARK
#undef QK_MARK

#ifdef DECODER_BLOCK_T512_QK16_AB
const uint64_t *decoder_hmx_qk16_ticks(const struct decoder_hmx *h) { return h->qk->ticks; }
#endif
#endif

#ifdef DECODER_BLOCK_PROFILE
const struct decoder_hmx_ticks *decoder_hmx_last_ticks(const struct decoder_hmx *h) { return &h->last; }
#endif
