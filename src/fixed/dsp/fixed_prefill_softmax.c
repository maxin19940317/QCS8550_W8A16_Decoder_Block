#include "fixed_prefill_softmax.h"
#include <math.h>
#include <string.h>
#ifdef __HVX__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

enum { MAX_DELTA = UINT16_MAX, MAX_ROWS = 512, FIRST_WEIGHT = 32768 };

size_t fixed_prefill_exp_table(double scale, uint16_t *table, size_t capacity) {
    if (!isfinite(scale) || scale <= 0 || !table) return 0;
    for (size_t i = 0; i < capacity && i <= MAX_DELTA; ++i) {
        table[i] = (uint16_t)(exp(-(double)i * scale) * FIRST_WEIGHT);
        if (!table[i]) {
#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_DIRECT_LOOKUP
            if (capacity == MAX_DELTA + 1u) {
                memset(table + i, 0, (capacity - i) * sizeof(*table));
                return capacity;
            }
#endif
            return i + 1;
        }
        if (i == MAX_DELTA) return i + 1;
    }
    return 0;
}

// Because reciprocal = floor((2^32 - 1)/sum), the estimate is at most one below floor(num/sum).
static uint16_t probability_code(uint16_t weight, uint32_t sum, uint32_t reciprocal) {
    const uint32_t num = (uint32_t)weight << 16;
    uint32_t q = (uint32_t)(((uint64_t)num * reciprocal) >> 32);
    q += (q + 1) * sum <= num;
    return q > UINT16_MAX ? UINT16_MAX : (uint16_t)q;
}

static uint16_t lookup(const uint16_t *table, size_t entries, uint16_t top, uint16_t score) {
    const size_t delta = top - score;
    return delta < entries ? table[delta] : 0;
}

#ifdef __HVX__
static inline HVX_Vector widen_product(HVX_Vector v, uint32_t n) {
    const HVX_Vector lo = Q6_Vw_vmpyie_VwVuh(v, Q6_V_vsplat_R((int)(n & 65535u)));
    const HVX_Vector hi = Q6_Vw_vmpyie_VwVuh(v, Q6_V_vsplat_R((int)(n >> 16)));
    return Q6_Vw_vadd_VwVw(lo, Q6_Vw_vasl_VwR(hi, 16));
}

static inline HVX_Vector probability_words(HVX_Vector w, uint32_t sum, uint32_t reciprocal) {
    const HVX_Vector one = Q6_V_vsplat_R(1);
    // Handle the only possible wrap of the 32-bit product separately.
    if (sum == FIRST_WEIGHT) {
#ifdef FIXED_PREFILL_MUTATION_SOFTMAX_PRE_SAT_SUM
        return Q6_Vw_vasl_VwR(w, 1);
#else
        return Q6_Vw_vmin_VwVw(Q6_Vw_vasl_VwR(w, 1), Q6_V_vsplat_R(UINT16_MAX));
#endif
    }
    const HVX_Vector q = Q6_Vuw_vlsr_VuwR(widen_product(w, reciprocal), 16);
    const HVX_Vector next = Q6_Vw_vadd_VwVw(q, one);
    const HVX_Vector num = Q6_Vw_vasl_VwR(w, 16);
    const HVX_Vector prod = widen_product(next, sum);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuwVuw(prod, num), q, next);
}

static void vector_softmax(const uint16_t *x, size_t n, const uint16_t *table, size_t entries, uint16_t *y) {
    const size_t vectors = n / 64;
    const HVX_Vector *input = (const HVX_Vector *)x;
    HVX_Vector maximum = Q6_V_vzero();
    for (size_t i = 0; i < vectors; ++i) maximum = Q6_Vuh_vmax_VuhVuh(maximum, input[i]);
    maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 64));
    maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 32));
    maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 16));
    maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 8));
    maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 4));
    maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 2));
    uint16_t top = (uint16_t)Q6_R_vextract_VR(maximum, 0);
    for (size_t i = vectors * 64; i < n; ++i)
        if (x[i] > top) top = x[i];
    uint32_t sum = 0;
    if (entries == MAX_DELTA + 1u) {
        for (size_t i = 0; i < n; ++i) {
            y[i] = table[top - x[i]];
            sum += y[i];
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            y[i] = lookup(table, entries, top, x[i]);
            sum += y[i];
        }
    }
    const uint32_t reciprocal = UINT32_MAX / sum;
    HVX_Vector *output = (HVX_Vector *)y;
    for (size_t i = 0; i < vectors; ++i) {
        const HVX_VectorPair weights = Q6_Wuw_vunpack_Vuh(output[i]);
        const HVX_Vector lo = probability_words(Q6_V_lo_W(weights), sum, reciprocal);
        const HVX_Vector hi = probability_words(Q6_V_hi_W(weights), sum, reciprocal);
        output[i] = Q6_Vuh_vpack_VwVw_sat(hi, lo);
    }
    for (size_t i = vectors * 64; i < n; ++i) y[i] = probability_code(y[i], sum, reciprocal);
}
#endif

int fixed_prefill_softmax(const uint16_t *scores, size_t visible, const uint16_t *table,
                          size_t entries, int allow_hvx, uint16_t *probability) {
    if (!scores || !table || !probability || !visible || visible > MAX_ROWS ||
        !entries || entries > MAX_DELTA + 1u || table[0] != FIRST_WEIGHT ||
        (entries <= MAX_DELTA && table[entries - 1])) return -1;
#ifdef __HVX__
    if (allow_hvx && visible >= 64 && !(((uintptr_t)scores | (uintptr_t)probability) & 127)) {
        vector_softmax(scores, visible, table, entries, probability);
        return 0;
    }
#else
    (void)allow_hvx;
#endif
    uint16_t top = 0;
    for (size_t i = 0; i < visible; ++i)
        if (scores[i] > top) top = scores[i];
    uint32_t sum = 0;
    for (size_t i = 0; i < visible; ++i) {
        probability[i] = lookup(table, entries, top, scores[i]);
        sum += probability[i];
    }
    const uint32_t reciprocal = UINT32_MAX / sum;
    for (size_t i = 0; i < visible; ++i)
        probability[i] = probability_code(probability[i], sum, reciprocal);
    return 0;
}

int fixed_prefill_softmax_tile(const uint16_t *scores, size_t rows, size_t first,
                               const uint16_t *table, size_t entries, int allow_hvx,
                               uint16_t *probability) {
    enum { HEADS = 14, COLUMNS = 512 };
    if (!scores || !table || !probability || !rows || rows > COLUMNS || first > COLUMNS - rows ||
        !entries || entries > MAX_DELTA + 1u || table[0] != FIRST_WEIGHT ||
        (entries <= MAX_DELTA && table[entries - 1])) return -1;
    for (size_t head = 0; head < HEADS; ++head)
        for (size_t row = 0; row < rows; ++row) {
            const size_t at = (head * rows + row) * COLUMNS;
            const size_t visible = first + row + 1;
            if (fixed_prefill_softmax(scores + at, visible, table, entries, allow_hvx,
                                      probability + at)) return -1;
            memset(probability + at + visible, 0, (COLUMNS - visible) * sizeof(*probability));
        }
    return 0;
}

#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
void fixed_prefill_av_pack_row(const uint16_t *probability, size_t head, size_t row,
                               const struct fixed_av_panel *panel) {
    const size_t width = panel->first + FIXED_AV_PANEL_ROWS;
    const size_t plane_bytes = width * FIXED_AV_PANEL_ROWS;
    const size_t visible = panel->first + row + 1;
    uint8_t *low = panel->bytes + head * 2 * plane_bytes;
    uint8_t *high = low + plane_bytes;
    uint32_t sum = 0;
    for (size_t col = 0; col < width; col += FIXED_AV_PANEL_COLS) {
        const size_t offset = fixed_av_panel_row_offset(row, col);
        const size_t remaining = col < visible ? visible - col : 0;
        const size_t count = remaining < FIXED_AV_PANEL_COLS ? remaining : FIXED_AV_PANEL_COLS;
        for (size_t lane = 0; lane < count; ++lane) {
            const uint16_t code = probability[col + lane];
            low[offset + lane] = (uint8_t)code;
            high[offset + lane] = (uint8_t)(code >> 8);
            sum += code;
        }
        if (count < FIXED_AV_PANEL_COLS) {
            memset(low + offset + count, 0, FIXED_AV_PANEL_COLS - count);
            memset(high + offset + count, 0, FIXED_AV_PANEL_COLS - count);
        }
    }
    panel->sums[head * FIXED_AV_PANEL_ROWS + row] = sum;
}


#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_OPT
#if defined(__HVX__) && defined(DECODER_BLOCK_FIXED_T512_SOFTMAX_NATIVE_QF32)
static inline HVX_Vector sm_splat_f(float x) {
    uint32_t b;
    memcpy(&b, &x, sizeof b);
    return Q6_V_vsplat_R((int)b);
}

static inline HVX_Vector sm_exp2_neg_u16_w(HVX_Vector delta_w, HVX_Vector v_scale_l2e,
                                           HVX_Vector v_clamp20, HVX_Vector v_127,
                                           HVX_Vector v_c0, HVX_Vector v_c1, HVX_Vector v_c2,
                                           HVX_Vector v_c3, HVX_Vector v_c4, HVX_Vector v_32768) {
    const HVX_Vector y = Q6_Vsf_vmin_VsfVsf(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(delta_w), v_scale_l2e)),
        v_clamp20);
    const HVX_Vector k = Q6_Vw_equals_Vsf(y);
    const HVX_Vector f = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(y, Q6_Vsf_equals_Vw(k)));
    const HVX_Vector p2k = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(v_127, k), 23);
    HVX_Vector poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_c4, f), v_c3));
    poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(poly, f), v_c2));
    poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(poly, f), v_c1));
    poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(poly, f), v_c0));
    const HVX_Vector w = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(poly, p2k)), v_32768));
    return Q6_Vw_equals_Vsf(w);
}
#endif
static int fixed_prefill_softmax_av_pack_impl(const uint16_t *scores, size_t visible,
                                              const uint16_t *table, size_t entries, int allow_hvx,
                                              size_t head, size_t row,
                                              const struct fixed_av_panel *panel,
                                              uint16_t *scratch_row, uint16_t *vtcm_scratch) {
    (void)vtcm_scratch;
    if (!scores || !table || !panel || !panel->bytes || !panel->sums || !scratch_row ||
        !visible || visible > MAX_ROWS || head >= 14 || row >= FIXED_AV_PANEL_ROWS ||
        panel->first > MAX_ROWS - FIXED_AV_PANEL_ROWS || (panel->first % FIXED_AV_PANEL_ROWS) ||
        visible != panel->first + row + 1 || !entries || entries > MAX_DELTA + 1u ||
        table[0] != FIRST_WEIGHT || (entries <= MAX_DELTA && table[entries - 1])) return -1;
#ifdef __HVX__
    if (allow_hvx && visible >= 64 && entries <= MAX_DELTA &&
        !(((uintptr_t)scores | (uintptr_t)scratch_row) & 127)) {
        const size_t vectors = visible / 64;
        const HVX_Vector *const input = (const HVX_Vector *)scores;
        HVX_Vector maximum = Q6_V_vzero();
        for (size_t i = 0; i < vectors; ++i) maximum = Q6_Vuh_vmax_VuhVuh(maximum, input[i]);
        maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 64));
        maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 32));
        maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 16));
        maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 8));
        maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 4));
        maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 2));
        uint16_t top = (uint16_t)Q6_R_vextract_VR(maximum, 0);
        for (size_t i = vectors * 64; i < visible; ++i)
            if (scores[i] > top) top = scores[i];

#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_NATIVE_QF32
        /* Explicit opt-in hardware-native HVX qf32 Softmax (0 scalar LUT loads, 0 widen_product). */
        const HVX_Vector vtop = Q6_Vh_vsplat_R((int)(int16_t)top);
        const HVX_Vector v_scale_l2e = sm_splat_f(panel->exp_scale_log2e);
        const HVX_Vector v_clamp20 = sm_splat_f(20.0f);
        const HVX_Vector v_127 = Q6_V_vsplat_R(127);
        const HVX_Vector v_c0 = sm_splat_f(1.0f);
        const HVX_Vector v_c1 = sm_splat_f(-0.69314718f);
        const HVX_Vector v_c2 = sm_splat_f(0.24022651f);
        const HVX_Vector v_c3 = sm_splat_f(-0.05550411f);
        const HVX_Vector v_c4 = sm_splat_f(0.00842478f);
        const HVX_Vector v_32768 = sm_splat_f(32768.0f);
        HVX_Vector v_wsum = Q6_V_vzero();
        HVX_Vector *const wout = (HVX_Vector *)scratch_row;
        for (size_t i = 0; i < vectors; ++i) {
            const HVX_Vector vdelta = Q6_Vh_vsub_VhVh(vtop, input[i]);
            const HVX_VectorPair pd = Q6_Wuw_vunpack_Vuh(vdelta);
            const HVX_Vector w0 = sm_exp2_neg_u16_w(Q6_V_lo_W(pd), v_scale_l2e, v_clamp20,
                                                    v_127, v_c0, v_c1, v_c2, v_c3, v_c4, v_32768);
            const HVX_Vector w1 = sm_exp2_neg_u16_w(Q6_V_hi_W(pd), v_scale_l2e, v_clamp20,
                                                    v_127, v_c0, v_c1, v_c2, v_c3, v_c4, v_32768);
            v_wsum = Q6_Vw_vadd_VwVw(v_wsum, Q6_Vw_vadd_VwVw(w0, w1));
            wout[i] = Q6_Vuh_vpack_VwVw_sat(w1, w0);
        }
        v_wsum = Q6_Vw_vadd_VwVw(v_wsum, Q6_V_vror_VR(v_wsum, 64));
        v_wsum = Q6_Vw_vadd_VwVw(v_wsum, Q6_V_vror_VR(v_wsum, 32));
        v_wsum = Q6_Vw_vadd_VwVw(v_wsum, Q6_V_vror_VR(v_wsum, 16));
        v_wsum = Q6_Vw_vadd_VwVw(v_wsum, Q6_V_vror_VR(v_wsum, 8));
        v_wsum = Q6_Vw_vadd_VwVw(v_wsum, Q6_V_vror_VR(v_wsum, 4));
        uint32_t sum = (uint32_t)Q6_R_vextract_VR(v_wsum, 0);
        for (size_t i = vectors * 64; i < visible; ++i) {
            const uint16_t e = lookup(table, entries, top, scores[i]);
            scratch_row[i] = e;
            sum += e;
        }
        if (!sum) sum = 1;
        const float inv_sum_f = 65536.0f / (float)sum;
        const HVX_Vector v_inv = sm_splat_f(inv_sum_f);
        const HVX_Vector v_max_f = sm_splat_f(65535.0f);
        const size_t width = panel->first + FIXED_AV_PANEL_ROWS;
        const size_t plane_bytes = width * FIXED_AV_PANEL_ROWS;
        uint8_t *const low = panel->bytes + head * 2 * plane_bytes;
        uint8_t *const high = low + plane_bytes;
        const HVX_Vector *const wvec = (const HVX_Vector *)scratch_row;
        HVX_Vector v_psum = Q6_V_vzero();
        for (size_t i = 0; i < vectors; ++i) {
            const HVX_VectorPair weights = Q6_Wuw_vunpack_Vuh(wvec[i]);
            const HVX_Vector lo = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(weights)), v_inv)),
                v_max_f));
            const HVX_Vector hi = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(weights)), v_inv)),
                v_max_f));
            const HVX_Vector prob = Q6_Vuh_vpack_VwVw_sat(hi, lo);
            v_psum = Q6_Vw_vadd_VwVw(v_psum, Q6_Vw_vadd_VwVw(lo, hi));
            uint8_t lo_buf[128] __attribute__((aligned(128)));
            uint8_t hi_buf[128] __attribute__((aligned(128)));
            *(HVX_Vector *)lo_buf = Q6_Vb_vpacke_VhVh(prob, prob);
            *(HVX_Vector *)hi_buf = Q6_Vb_vpacko_VhVh(prob, prob);
            const size_t col0 = i * 64;
            const size_t off0 = fixed_av_panel_row_offset(row, col0);
            const size_t off1 = fixed_av_panel_row_offset(row, col0 + 32);
            memcpy(low + off0, lo_buf, 32);
            memcpy(low + off1, lo_buf + 32, 32);
            memcpy(high + off0, hi_buf, 32);
            memcpy(high + off1, hi_buf + 32, 32);
        }
        v_psum = Q6_Vw_vadd_VwVw(v_psum, Q6_V_vror_VR(v_psum, 64));
        v_psum = Q6_Vw_vadd_VwVw(v_psum, Q6_V_vror_VR(v_psum, 32));
        v_psum = Q6_Vw_vadd_VwVw(v_psum, Q6_V_vror_VR(v_psum, 16));
        v_psum = Q6_Vw_vadd_VwVw(v_psum, Q6_V_vror_VR(v_psum, 8));
        v_psum = Q6_Vw_vadd_VwVw(v_psum, Q6_V_vror_VR(v_psum, 4));
        uint32_t panel_sum = (uint32_t)Q6_R_vextract_VR(v_psum, 0);
        const uint32_t reciprocal = UINT32_MAX / sum;
        for (size_t col = vectors * 64; col < width; col += FIXED_AV_PANEL_COLS) {
            const size_t offset = fixed_av_panel_row_offset(row, col);
            const size_t remaining = col < visible ? visible - col : 0;
            const size_t count = remaining < FIXED_AV_PANEL_COLS ? remaining : FIXED_AV_PANEL_COLS;
            for (size_t lane = 0; lane < count; ++lane) {
                const uint16_t code = probability_code(scratch_row[col + lane], sum, reciprocal);
                low[offset + lane] = (uint8_t)code;
                high[offset + lane] = (uint8_t)(code >> 8);
                panel_sum += code;
            }
            if (count < FIXED_AV_PANEL_COLS) {
                memset(low + offset + count, 0, FIXED_AV_PANEL_COLS - count);
                memset(high + offset + count, 0, FIXED_AV_PANEL_COLS - count);
            }
        }
        panel->sums[head * FIXED_AV_PANEL_ROWS + row] = panel_sum;
        return 0;
#else
        const HVX_Vector vtop = Q6_Vh_vsplat_R((int)(int16_t)top);
        const HVX_Vector vlast = Q6_Vh_vsplat_R((int)(int16_t)(entries - 1u));
        uint32_t sum = 0;
        for (size_t i = 0; i < vectors; ++i) {
            uint16_t deltas[64] __attribute__((aligned(128)));
            *(HVX_Vector *)deltas = Q6_Vuh_vmin_VuhVuh(Q6_Vh_vsub_VhVh(vtop, input[i]), vlast);
            uint16_t *const dst16 = scratch_row + i * 64;
            for (size_t k = 0; k < 64; k += 4) {
                const uint32_t e0 = table[deltas[k]];
                const uint32_t e1 = table[deltas[k + 1]];
                const uint32_t e2 = table[deltas[k + 2]];
                const uint32_t e3 = table[deltas[k + 3]];
                sum += e0 + e1 + e2 + e3;
                const uint32_t p0 = e0 | (e1 << 16);
                const uint32_t p1 = e2 | (e3 << 16);
                memcpy(dst16 + k, &p0, sizeof p0);
                memcpy(dst16 + k + 2, &p1, sizeof p1);
            }
        }
        for (size_t i = vectors * 64; i < visible; ++i) {
            const uint16_t e = lookup(table, entries, top, scores[i]);
            scratch_row[i] = e;
            sum += e;
        }

        const uint32_t reciprocal = UINT32_MAX / sum;
        const size_t width = panel->first + FIXED_AV_PANEL_ROWS;
        const size_t plane_bytes = width * FIXED_AV_PANEL_ROWS;
        uint8_t *const low = panel->bytes + head * 2 * plane_bytes;
        uint8_t *const high = low + plane_bytes;
        const HVX_Vector *const wvec = (const HVX_Vector *)scratch_row;
        HVX_Vector v_psum = Q6_V_vzero();
        for (size_t i = 0; i < vectors; ++i) {
            const HVX_VectorPair weights = Q6_Wuw_vunpack_Vuh(wvec[i]);
            const HVX_Vector lo = probability_words(Q6_V_lo_W(weights), sum, reciprocal);
            const HVX_Vector hi = probability_words(Q6_V_hi_W(weights), sum, reciprocal);
            const HVX_Vector prob = Q6_Vuh_vpack_VwVw_sat(hi, lo);
            v_psum = Q6_Vw_vadd_VwVw(v_psum, Q6_Vw_vadd_VwVw(lo, hi));
            uint8_t lo_buf[128] __attribute__((aligned(128)));
            uint8_t hi_buf[128] __attribute__((aligned(128)));
            *(HVX_Vector *)lo_buf = Q6_Vb_vpacke_VhVh(prob, prob);
            *(HVX_Vector *)hi_buf = Q6_Vb_vpacko_VhVh(prob, prob);
            const size_t col0 = i * 64;
            const size_t off0 = fixed_av_panel_row_offset(row, col0);
            const size_t off1 = fixed_av_panel_row_offset(row, col0 + 32);
            memcpy(low + off0, lo_buf, 32);
            memcpy(low + off1, lo_buf + 32, 32);
            memcpy(high + off0, hi_buf, 32);
            memcpy(high + off1, hi_buf + 32, 32);
        }
        v_psum = Q6_Vw_vadd_VwVw(v_psum, Q6_V_vror_VR(v_psum, 64));
        v_psum = Q6_Vw_vadd_VwVw(v_psum, Q6_V_vror_VR(v_psum, 32));
        v_psum = Q6_Vw_vadd_VwVw(v_psum, Q6_V_vror_VR(v_psum, 16));
        v_psum = Q6_Vw_vadd_VwVw(v_psum, Q6_V_vror_VR(v_psum, 8));
        v_psum = Q6_Vw_vadd_VwVw(v_psum, Q6_V_vror_VR(v_psum, 4));
        uint32_t panel_sum = (uint32_t)Q6_R_vextract_VR(v_psum, 0);

        for (size_t col = vectors * 64; col < width; col += FIXED_AV_PANEL_COLS) {
            const size_t offset = fixed_av_panel_row_offset(row, col);
            const size_t remaining = col < visible ? visible - col : 0;
            const size_t count = remaining < FIXED_AV_PANEL_COLS ? remaining : FIXED_AV_PANEL_COLS;
            for (size_t lane = 0; lane < count; ++lane) {
                const uint16_t code = probability_code(scratch_row[col + lane], sum, reciprocal);
                low[offset + lane] = (uint8_t)code;
                high[offset + lane] = (uint8_t)(code >> 8);
                panel_sum += code;
            }
            if (count < FIXED_AV_PANEL_COLS) {
                memset(low + offset + count, 0, FIXED_AV_PANEL_COLS - count);
                memset(high + offset + count, 0, FIXED_AV_PANEL_COLS - count);
            }
        }
        panel->sums[head * FIXED_AV_PANEL_ROWS + row] = panel_sum;
        return 0;
#endif
    }
#endif
    if (fixed_prefill_softmax(scores, visible, table, entries, allow_hvx, scratch_row)) return -1;
    fixed_prefill_av_pack_row(scratch_row, head, row, panel);
    return 0;
}

int fixed_prefill_softmax_av_pack(const uint16_t *scores, size_t visible, const uint16_t *table,
                                  size_t entries, int allow_hvx, size_t head, size_t row,
                                  const struct fixed_av_panel *panel, uint16_t *scratch_row) {
    return fixed_prefill_softmax_av_pack_impl(scores, visible, table, entries, allow_hvx,
                                              head, row, panel, scratch_row, NULL);
}

#endif
#endif
