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
        if (!table[i] || i == MAX_DELTA) return i + 1;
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
    if (sum == FIRST_WEIGHT) return Q6_Vw_vasl_VwR(w, 1);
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
