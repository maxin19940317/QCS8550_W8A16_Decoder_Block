// Attention heads split over the linear workers. Every head runs the same HVX QK, scalar softmax, HVX AV
// and division as the single-thread loop, on its own score buffer, so the result does not depend on the
// number of parts.
#ifndef QCS_DECODER_BLOCK_ATTN_SPLIT_H
#define QCS_DECODER_BLOCK_ATTN_SPLIT_H
#include "attention_hvx.h"
#include "decoder_block.h"
#include <math.h>
#if defined(DECODER_BLOCK_T512_NORM_AB) || defined(DECODER_BLOCK_T512_AV16_TIMING)
#ifndef DECODER_BLOCK_AV16_DETAIL_CLOCK
#include <HAP_perf.h>
#endif
#endif
#ifdef DECODER_BLOCK_T512_SOFTMAX_HVX
#include "softmax_hvx.h"
#endif

enum { DECODER_BLOCK_HEADS = DECODER_BLOCK_HIDDEN / DECODER_BLOCK_HEAD };

struct decoder_block_attn {
    const float *query;                    // DECODER_BLOCK_HIDDEN values, 128-byte aligned
    const float *key, *fresh_key;          // committed rows and rows of the current call
    const float *value, *fresh_value;
    unsigned n_old, n;                     // committed rows and rows this token attends to
    int prefetch;
    float *score;                          // parts * DECODER_BLOCK_CAPACITY values
    float *att;                            // DECODER_BLOCK_HIDDEN values, 128-byte aligned
    int *status;                           // one per part
#ifdef DECODER_BLOCK_T512_QK16_ENABLED
    float *qk16_scores;                    // [heads][64][512], disjoint heads per part
#endif
#ifdef DECODER_BLOCK_T512_AV16_ENABLED
    const int16_t *av16_values;            // [512][KV], panels committed to scratch
    const float *av16_scales;              // [16][KV], one scale per closed panel/channel
#endif
#ifdef DECODER_BLOCK_T512_AV16_HMX
    float *av16_sums;                      // [heads][64], disjoint heads per worker
    uint16_t *av16_probability;            // [heads][64][512]
    int av16_finalize;
#endif
#ifdef DECODER_BLOCK_T512_AV16_TIMING
    uint64_t *av16_worker_ticks;           // [parts][2], worker time (not wall)
#endif
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
    uint64_t *av16_detail;
#endif
#ifdef DECODER_BLOCK_T512_NORM_RECIP_ENABLED
    int normalize_hvx;
#endif
#ifdef DECODER_BLOCK_T512_NORM_AB
    uint64_t *norm_ticks;                  // one counter per part
#endif
#ifdef DECODER_BLOCK_T512_SOFTMAX_HVX
    float *softmax_scratch;                // parts * DECODER_BLOCK_BATCH, or NULL for scalar expf
#endif
#ifdef DECODER_BLOCK_PROFILE
    uint64_t *exp_calls, *exp_skippable;   // parts * DECODER_BLOCK_EXP_KINDS, one row per part
#endif
#ifdef DECODER_BLOCK_T512_ATTN
    unsigned rows;                        // zero uses the single-row path
    float *pair_score;                    // parts * DECODER_BLOCK_BATCH
    float *quad_score;                    // parts * 3 * DECODER_BLOCK_BATCH
    float *oct_score;                     // parts * 7 * DECODER_BLOCK_BATCH
#endif
};

static inline void decoder_block_attn_normalize(const struct decoder_block_attn *a, int part,
                                                float *att, float sum) {
#ifdef DECODER_BLOCK_T512_NORM_AB
    const uint64_t before = a->norm_ticks ? HAP_perf_get_qtimer_count() : 0;
#else
    (void)part;
#endif
#ifdef DECODER_BLOCK_T512_NORM_RECIP_ENABLED
    // A validated T512 softmax sum is ordinarily in [1, 512]. Preserve division outside that
    // range, including tiny positive sums for which computing a reciprocal could overflow.
    if (a->normalize_hvx && sum >= 1.0f && sum <= (float)DECODER_BLOCK_BATCH) {
        if (sum != 1.0f) {
            const float inverse = 1.0f / sum;
            int bits;
            memcpy(&bits, &inverse, sizeof(bits));
            const HVX_Vector inv = Q6_V_vsplat_R(bits);
            HVX_Vector *v = (HVX_Vector *)att;
            v[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v[0], inv));
            v[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v[1], inv));
        }
    } else
#else
    (void)a;
#endif
    {
        for (int d = 0; d < DECODER_BLOCK_HEAD; ++d) att[d] /= sum;
    }
#ifdef DECODER_BLOCK_T512_NORM_AB
    if (a->norm_ticks) a->norm_ticks[part] += HAP_perf_get_qtimer_count() - before;
#endif
}

static inline float decoder_block_softmax_weights(const struct decoder_block_attn *a, int part,
                                                   float *score, unsigned n, float max) {
#ifndef DECODER_BLOCK_PROFILE
    (void)a;
    (void)part;
#endif
#ifdef DECODER_BLOCK_T512_SOFTMAX_HVX
    if (a->softmax_scratch && n >= DECODER_BLOCK_ATTN_PARALLEL_ROWS) {
#ifdef DECODER_BLOCK_PROFILE
        for (unsigned p = 0; p < n; ++p)
            DECODER_BLOCK_EXP_COUNT(a->exp_calls + part * DECODER_BLOCK_EXP_KINDS,
                                    a->exp_skippable + part * DECODER_BLOCK_EXP_KINDS,
                                    DECODER_BLOCK_EXP_SOFTMAX, score[p] - max);
#endif
        float sum;
        if (decoder_block_softmax_hvx(score, n, max, a->softmax_scratch + part * DECODER_BLOCK_BATCH, &sum))
            return NAN;
        return sum;
    }
#endif
    float sum = 0;
    for (unsigned p = 0; p < n; ++p) {
#ifdef DECODER_BLOCK_PROFILE
        DECODER_BLOCK_EXP_COUNT(a->exp_calls + part * DECODER_BLOCK_EXP_KINDS,
                                a->exp_skippable + part * DECODER_BLOCK_EXP_KINDS,
                                DECODER_BLOCK_EXP_SOFTMAX, score[p] - max);
#endif
        score[p] = expf(score[p] - max);
        sum += score[p];
    }
    return sum;
}

#ifdef DECODER_BLOCK_T512_QK16_ENABLED
#ifdef DECODER_BLOCK_T512_AV16_ENABLED
static inline int decoder_block_av16_probability(float weight, uint16_t *out) {
    const float x = weight * 65535.0f;
    if (!isfinite(x) || x < 0.0f) return DECODER_BLOCK_BLOCK_NUMERIC;
    if (x >= 65535.0f) {
        *out = UINT16_MAX;
    } else {
        const unsigned integer = (unsigned)x;
        *out = (uint16_t)(integer + (x - (float)integer >= 0.5f));
    }
    return DECODER_BLOCK_OK;
}
#ifdef DECODER_BLOCK_T512_AV16_P16_HVX
static inline HVX_Vector decoder_block_av16_p16_round(HVX_Vector weight) {
    const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1);
    const HVX_Vector limit = Q6_V_vsplat_R(0x3f800000);
    const HVX_Vector scale = Q6_V_vsplat_R(0x477fff00); // 65535.0f
    weight = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(
        Q6_V_vand_VV(weight, Q6_V_vsplat_R(0x7fffffff)), zero), zero, weight);
    weight = Q6_Vsf_vmin_VsfVsf(weight, limit);
    const HVX_Vector x = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(weight, scale));
    const HVX_Vector exponent = Q6_Vuw_vlsr_VuwR(x, 23);
    const HVX_Vector shift = Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150), exponent),
                                              Q6_V_vsplat_R(31));
    const HVX_Vector mantissa = Q6_V_vor_VV(Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffff)),
                                           Q6_V_vsplat_R(0x800000));
    const HVX_Vector half = Q6_Vw_vasl_VwVw(one, Q6_Vw_vsub_VwVw(shift, one));
    const HVX_Vector result = Q6_Vw_vlsr_VwVw(Q6_Vw_vadd_VwVw(mantissa, half), shift);
    return Q6_Vw_vmax_VwVw(result, zero);
}

#ifndef DECODER_BLOCK_T512_AV16_FUSED_P16
static __attribute__((noinline)) int decoder_block_av16_probability_hvx(const float *score, unsigned count,
                                                                      uint16_t *probability) {
    const HVX_Vector zero = Q6_V_vzero(), mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector exp = Q6_V_vsplat_R(0x7f800000);
    for (unsigned p = 0; p < count; p += 64) {
        const HVX_Vector a = *(const HVX_Vector *)(score + p);
        const HVX_Vector b = *(const HVX_Vector *)(score + p + 32);
        const HVX_Vector aa = Q6_V_vand_VV(a, mask), bb = Q6_V_vand_VV(b, mask);
        HVX_Vector bad = Q6_V_vor_VV(
            Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(aa, exp), exp), Q6_V_vsplat_R(1), zero),
            Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(bb, exp), exp), Q6_V_vsplat_R(1), zero));
        bad = Q6_V_vor_VV(bad, Q6_V_vmux_QVV(
            Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(zero, a), Q6_Q_vcmp_gt_VwVw(aa, zero)), Q6_V_vsplat_R(1), zero));
        bad = Q6_V_vor_VV(bad, Q6_V_vmux_QVV(
            Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(zero, b), Q6_Q_vcmp_gt_VwVw(bb, zero)), Q6_V_vsplat_R(1), zero));
        for (int shift = 64; shift >= 4; shift /= 2)
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, shift));
        if (Q6_R_vextract_VR(bad, 0)) return DECODER_BLOCK_BLOCK_NUMERIC;
        *(HVX_Vector *)(probability + p) = Q6_Vuh_vpack_VwVw_sat(
            decoder_block_av16_p16_round(b), decoder_block_av16_p16_round(a));
    }
    return DECODER_BLOCK_OK;
}
#endif
#endif
#endif
#ifndef DECODER_BLOCK_T512_AV16_FUSED_P16
static float decoder_block_qk16_weights(const struct decoder_block_attn *a, int part, float *score, unsigned n) {
    float maximum = -1e30f;
    for (unsigned p = 0; p < n; ++p) {
        if (score[p] > maximum) maximum = score[p];
    }
    return decoder_block_softmax_weights(a, part, score, n, maximum);
}
#endif

#ifdef DECODER_BLOCK_T512_AV16_FUSED_P16
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
#ifndef DECODER_BLOCK_AV16_DETAIL_CLOCK
#define DECODER_BLOCK_AV16_DETAIL_CLOCK() HAP_perf_get_qtimer_count()
#endif
#define AV16_DETAIL_MARK(field) do { \
    const uint64_t now_ = DECODER_BLOCK_AV16_DETAIL_CLOCK(); \
    detail[field] += now_ - mark; mark = now_; \
} while (0)
#else
#define AV16_DETAIL_MARK(field) ((void)0)
#endif
static __attribute__((noinline)) int decoder_block_av16_fused_weights(
        const struct decoder_block_attn *a, int part, float *score, unsigned n,
        uint16_t *probability, float *sum_out) {
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
    uint64_t *detail = a->av16_detail + (size_t)part * DECODER_AV16_DETAIL_FIELDS;
    uint64_t mark = DECODER_BLOCK_AV16_DETAIL_CLOCK();
    const uint64_t start = mark;
    ++detail[DECODER_AV16_DETAIL_ROWS];
    detail[DECODER_AV16_DETAIL_ELEMENTS] += n;
#endif
    float maximum = -1e30f;
    for (unsigned p = 0; p < n; ++p) {
        if (isnan(score[p]) || score[p] == INFINITY) return DECODER_BLOCK_BLOCK_NUMERIC;
        if (score[p] > maximum) maximum = score[p];
    }
    AV16_DETAIL_MARK(DECODER_AV16_DETAIL_MAX);
    if (n < DECODER_BLOCK_ATTN_PARALLEL_ROWS || !a->softmax_scratch) {
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
        ++detail[DECODER_AV16_DETAIL_SHORT_ROWS];
#endif
        *sum_out = decoder_block_softmax_weights(a, part, score, n, maximum);
        for (unsigned p = 0; p < n / 32 * 32; ++p)
            if (decoder_block_av16_probability(score[p], &probability[p])) return DECODER_BLOCK_BLOCK_NUMERIC;
        AV16_DETAIL_MARK(DECODER_AV16_DETAIL_SHORT);
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
        detail[DECODER_AV16_DETAIL_TOTAL] += mark - start;
#endif
        return DECODER_BLOCK_OK;
    }
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
    ++detail[DECODER_AV16_DETAIL_LONG_ROWS];
    detail[DECODER_AV16_DETAIL_TAIL_ELEMENTS] += n & 31u;
#endif
    float *scratch = a->softmax_scratch + part * DECODER_BLOCK_BATCH;
    const unsigned vector_count = n & ~31u, complete = n / 32 * 32;
    int finite = 1;
    for (unsigned p = 0; p < vector_count; ++p) {
        scratch[p] = score[p] - maximum;
        finite = finite && isfinite(scratch[p]);
#ifdef DECODER_BLOCK_PROFILE
        DECODER_BLOCK_EXP_COUNT(a->exp_calls + part * DECODER_BLOCK_EXP_KINDS,
                                a->exp_skippable + part * DECODER_BLOCK_EXP_KINDS,
                                DECODER_BLOCK_EXP_SOFTMAX, scratch[p]);
#endif
    }
#ifdef DECODER_BLOCK_PROFILE
    for (unsigned p = vector_count; p < n; ++p)
        DECODER_BLOCK_EXP_COUNT(a->exp_calls + part * DECODER_BLOCK_EXP_KINDS,
                                a->exp_skippable + part * DECODER_BLOCK_EXP_KINDS,
                                DECODER_BLOCK_EXP_SOFTMAX, score[p] - maximum);
#endif
    AV16_DETAIL_MARK(DECODER_AV16_DETAIL_PREP);
    if (finite) {
        if (qhmath_hvx_exp_af(scratch, score, vector_count)) return DECODER_BLOCK_BLOCK_NUMERIC;
        AV16_DETAIL_MARK(DECODER_AV16_DETAIL_QH);
    } else {
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
        ++detail[DECODER_AV16_DETAIL_FALLBACK_ROWS];
#endif
        for (unsigned p = 0; p < vector_count; ++p) score[p] = expf(scratch[p]);
        AV16_DETAIL_MARK(DECODER_AV16_DETAIL_FALLBACK);
    }
    const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1), mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector exp = Q6_V_vsplat_R(0x7f800000);
    HVX_Vector accum = Q6_Vqf32_vmpy_VsfVsf(zero, zero), bad = zero;
    unsigned p = 0;
    for (; p + 64 <= complete; p += 64) {
        const HVX_Vector x = *(const HVX_Vector *)(score + p);
        const HVX_Vector y = *(const HVX_Vector *)(score + p + 32);
        const HVX_Vector ax = Q6_V_vand_VV(x, mask), ay = Q6_V_vand_VV(y, mask);
        bad = Q6_V_vor_VV(bad, Q6_V_vmux_QVV(
            Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(ax, exp), exp), one, zero));
        bad = Q6_V_vor_VV(bad, Q6_V_vmux_QVV(
            Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(ay, exp), exp), one, zero));
        bad = Q6_V_vor_VV(bad, Q6_V_vmux_QVV(
            Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(zero, x), Q6_Q_vcmp_gt_VwVw(ax, zero)), one, zero));
        bad = Q6_V_vor_VV(bad, Q6_V_vmux_QVV(
            Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(zero, y), Q6_Q_vcmp_gt_VwVw(ay, zero)), one, zero));
        accum = Q6_Vqf32_vadd_Vqf32Vqf32(accum, Q6_Vqf32_vadd_VsfVsf(x, y));
        *(HVX_Vector *)(probability + p) = Q6_Vuh_vpack_VwVw_sat(
            decoder_block_av16_p16_round(y), decoder_block_av16_p16_round(x));
    }
    for (int shift = 64; shift >= 4; shift /= 2)
        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, shift));
    if (Q6_R_vextract_VR(bad, 0)) return DECODER_BLOCK_BLOCK_NUMERIC;
    float sum = decoder_block_hsum_qf32(accum);
    for (; p < vector_count; ++p) {
        sum += score[p];
        if (decoder_block_av16_probability(score[p], &probability[p])) return DECODER_BLOCK_BLOCK_NUMERIC;
    }
    AV16_DETAIL_MARK(DECODER_AV16_DETAIL_PACK);
    for (; p < n; ++p) {
        score[p] = expf(score[p] - maximum);
        sum += score[p];
    }
    AV16_DETAIL_MARK(DECODER_AV16_DETAIL_TAIL);
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
    detail[DECODER_AV16_DETAIL_TOTAL] += mark - start;
#endif
    *sum_out = sum;
    return DECODER_BLOCK_OK;
}
#undef AV16_DETAIL_MARK
#endif

#ifdef DECODER_BLOCK_T512_AV16_SCALAR
static int decoder_block_av16_scalar(const struct decoder_block_attn *a, int part, int head, unsigned offset) {
    enum { TILE_ROWS = 64, PANEL = 32 };
    float *scores = a->qk16_scores + (size_t)head * TILE_ROWS * DECODER_BLOCK_BATCH;
    for (unsigned row = 0; row < TILE_ROWS; ++row) {
        const unsigned n = a->n + row, complete = n / PANEL * PANEL;
        float *score = scores + (size_t)row * DECODER_BLOCK_BATCH;
        const float sum = decoder_block_qk16_weights(a, part, score, n);
        if (sum <= 0.0f || !isfinite(sum)) return DECODER_BLOCK_BLOCK_NUMERIC;
        float *att = a->att + (size_t)row * DECODER_BLOCK_HIDDEN + head * DECODER_BLOCK_HEAD;
        for (int d = 0; d < DECODER_BLOCK_HEAD; ++d) att[d] = 0.0f;
        for (unsigned begin = 0; begin < complete; begin += PANEL) {
            uint16_t probability[PANEL];
            for (unsigned p = 0; p < PANEL; ++p) {
                if (decoder_block_av16_probability(score[begin + p], &probability[p]))
                    return DECODER_BLOCK_BLOCK_NUMERIC;
            }
            const float *scale = a->av16_scales + (begin / PANEL) * DECODER_BLOCK_KV + offset;
            for (int d = 0; d < DECODER_BLOCK_HEAD; ++d) {
                int64_t dot = 0;
                for (unsigned p = 0; p < PANEL; ++p)
                    dot += (int64_t)probability[p] *
                           a->av16_values[(begin + p) * DECODER_BLOCK_KV + offset + d];
                att[d] += (float)dot * (scale[d] / 65535.0f);
            }
        }
        for (unsigned p = complete; p < n; ++p) {
            const float *v = a->fresh_value + (size_t)p * DECODER_BLOCK_KV + offset;
            for (int d = 0; d < DECODER_BLOCK_HEAD; ++d) att[d] += score[p] * v[d];
        }
        decoder_block_attn_normalize(a, part, att, sum);
        for (int d = 0; d < DECODER_BLOCK_HEAD; ++d)
            if (!isfinite(att[d])) return DECODER_BLOCK_BLOCK_NUMERIC;
    }
    return DECODER_BLOCK_OK;
}
#endif
#ifdef DECODER_BLOCK_T512_AV16_HMX
static int decoder_block_av16_softmax(const struct decoder_block_attn *a, int part, int head) {
    float *score = a->qk16_scores + (size_t)head * 64 * DECODER_BLOCK_BATCH;
    for (int row = 0; row < 64; ++row) {
#ifdef DECODER_BLOCK_T512_AV16_TIMING
        const uint64_t start = HAP_perf_get_qtimer_count();
#endif
        float *row_score = score + (size_t)row * DECODER_BLOCK_BATCH;
        const unsigned n = a->n + row;
        uint16_t *probability = a->av16_probability +
            ((size_t)head * 64 + row) * DECODER_BLOCK_BATCH;
#ifdef DECODER_BLOCK_T512_AV16_FUSED_P16
        float sum;
        if (decoder_block_av16_fused_weights(a, part, row_score, n, probability, &sum))
            return DECODER_BLOCK_BLOCK_NUMERIC;
#else
        const float sum = decoder_block_qk16_weights(a, part, row_score, n);
#endif
#ifdef DECODER_BLOCK_T512_AV16_TIMING
        const uint64_t midpoint = HAP_perf_get_qtimer_count();
        a->av16_worker_ticks[part * 2] += midpoint - start;
#endif
        if (!(sum > 0.0f) || !isfinite(sum)) return DECODER_BLOCK_BLOCK_NUMERIC;
#ifndef DECODER_BLOCK_T512_AV16_FUSED_P16
        const unsigned complete = n / 32 * 32;
#ifdef DECODER_BLOCK_T512_AV16_P16_HVX
        const unsigned vector_count = complete & ~63u;
        if (decoder_block_av16_probability_hvx(row_score, vector_count, probability))
            return DECODER_BLOCK_BLOCK_NUMERIC;
#else
        const unsigned vector_count = 0;
#endif
        for (unsigned p = vector_count; p < complete; ++p)
            if (decoder_block_av16_probability(row_score[p], &probability[p]))
                return DECODER_BLOCK_BLOCK_NUMERIC;
#endif
#ifdef DECODER_BLOCK_T512_AV16_TIMING
        a->av16_worker_ticks[part * 2 + 1] += HAP_perf_get_qtimer_count() - midpoint;
#endif
        a->av16_sums[head * 64 + row] = sum;
    }
    return DECODER_BLOCK_OK;
}

static inline int decoder_block_av16_nonfinite(HVX_Vector a, HVX_Vector b) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector exp_mask = Q6_V_vsplat_R(0x7f800000);
    HVX_Vector bad = Q6_V_vor_VV(
        Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(a, exp_mask), exp_mask),
                      Q6_V_vsplat_R(1), zero),
        Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(b, exp_mask), exp_mask),
                      Q6_V_vsplat_R(1), zero));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
    return Q6_R_vextract_VR(bad, 0) != 0;
}

static __attribute__((noinline)) int decoder_block_av16_finalize(const struct decoder_block_attn *a, int part,
                                                                int head, unsigned offset) {
    const HVX_Vector zero = Q6_V_vzero();
    float *scores = a->qk16_scores + (size_t)head * 64 * DECODER_BLOCK_BATCH;
    for (unsigned row = 0; row < 64; ++row) {
#ifdef DECODER_BLOCK_T512_AV16_TIMING
        const uint64_t start = HAP_perf_get_qtimer_count();
#endif
        const unsigned n = a->n + row, complete = n / 32 * 32;
        const float *score = scores + (size_t)row * DECODER_BLOCK_BATCH;
        HVX_Vector *out = (HVX_Vector *)(a->att + (size_t)row * DECODER_BLOCK_HIDDEN +
                                           head * DECODER_BLOCK_HEAD);
        if (decoder_block_av16_nonfinite(out[0], out[1])) return DECODER_BLOCK_BLOCK_NUMERIC;
        HVX_Vector lo = Q6_Vqf32_vadd_VsfVsf(out[0], zero);
        HVX_Vector hi = Q6_Vqf32_vadd_VsfVsf(out[1], zero);
        for (unsigned p = complete; p < n; ++p)
            decoder_block_av_row(&lo, &hi, score[p], a->fresh_value + (size_t)p * DECODER_BLOCK_KV + offset);
        out[0] = Q6_Vsf_equals_Vqf32(lo);
        out[1] = Q6_Vsf_equals_Vqf32(hi);
#ifdef DECODER_BLOCK_T512_AV16_TIMING
        const uint64_t midpoint = HAP_perf_get_qtimer_count();
        a->av16_worker_ticks[part * 2] += midpoint - start;
#endif
        const float sum = a->av16_sums[head * 64 + row];
        if (!(sum > 0.0f) || !isfinite(sum)) return DECODER_BLOCK_BLOCK_NUMERIC;
        decoder_block_attn_normalize(a, part, (float *)out, sum);
        if (decoder_block_av16_nonfinite(out[0], out[1])) return DECODER_BLOCK_BLOCK_NUMERIC;
#ifdef DECODER_BLOCK_T512_AV16_TIMING
        a->av16_worker_ticks[part * 2 + 1] += HAP_perf_get_qtimer_count() - midpoint;
#endif
    }
    return DECODER_BLOCK_OK;
}
#endif
#ifndef DECODER_BLOCK_T512_AV16_ENABLED
static int decoder_block_qk16_av(const struct decoder_block_attn *a, int part, int head, unsigned offset) {
    enum { TILE_ROWS = 64 };
    float *score = a->qk16_scores + (size_t)head * TILE_ROWS * DECODER_BLOCK_BATCH;
    for (unsigned row = 0; row < TILE_ROWS; row += 2) {
        const unsigned n = a->n + row;
        float *score0 = score + (size_t)row * DECODER_BLOCK_BATCH, *score1 = score0 + DECODER_BLOCK_BATCH;
        const float sum0 = decoder_block_qk16_weights(a, part, score0, n);
        const float sum1 = decoder_block_qk16_weights(a, part, score1, n + 1);
        if (sum0 <= 0 || !isfinite(sum0) || sum1 <= 0 || !isfinite(sum1)) return DECODER_BLOCK_BLOCK_NUMERIC;
        float *att0 = a->att + (size_t)row * DECODER_BLOCK_HIDDEN + head * DECODER_BLOCK_HEAD;
        float *att1 = att0 + DECODER_BLOCK_HIDDEN;
        decoder_block_av_pair(a->value, a->fresh_value, a->n_old, n, offset,
                              score0, score1, att0, att1, a->prefetch);
        decoder_block_attn_normalize(a, part, att0, sum0);
        decoder_block_attn_normalize(a, part, att1, sum1);
    }
    return DECODER_BLOCK_OK;
}
#endif
#endif

// Part `part` owns heads part, part + parts, ... for every row in the job.
static void decoder_block_attn_part(const struct decoder_block_attn *a, int part, int parts) {
    float *score = a->score + (size_t)part * DECODER_BLOCK_CAPACITY;
    unsigned rows = 1;
#ifdef DECODER_BLOCK_T512_ATTN
    if (a->rows) rows = a->rows;
#endif
    a->status[part] = DECODER_BLOCK_OK;
    for (int h = part; h < DECODER_BLOCK_HEADS; h += parts) {
        const unsigned offset = h / 7 * DECODER_BLOCK_HEAD;
#ifdef DECODER_BLOCK_T512_QK16_ENABLED
        if (a->qk16_scores) {
#ifdef DECODER_BLOCK_T512_AV16_SCALAR
            const int rc = decoder_block_av16_scalar(a, part, h, offset);
#elif defined(DECODER_BLOCK_T512_AV16_HMX)
            const int rc = a->av16_finalize ? decoder_block_av16_finalize(a, part, h, offset) :
                                             decoder_block_av16_softmax(a, part, h);
#else
            const int rc = decoder_block_qk16_av(a, part, h, offset);
#endif
            if (rc) {
                a->status[part] = rc;
                return;
            }
            continue;
        }
#endif
        unsigned row = 0;
#ifdef DECODER_BLOCK_T512_ATTN
        if (a->oct_score) {
            float *extra = a->oct_score + part * 7 * DECODER_BLOCK_BATCH;
            float *scores[8] = {score};
            float maxima[8], sums[8];
            for (int i = 1; i < 8; ++i) scores[i] = extra + (i - 1) * DECODER_BLOCK_BATCH;
            for (; row + 7 < rows; row += 8) {
                const unsigned n = a->n + row;
                const size_t index = (size_t)row * DECODER_BLOCK_HIDDEN + h * DECODER_BLOCK_HEAD;
                decoder_block_qk_oct(a->query + index, a->key, a->fresh_key, a->n_old, n, offset,
                                     score, extra, maxima, a->prefetch);
                for (int i = 0; i < 8; ++i) {
                    sums[i] = decoder_block_softmax_weights(a, part, scores[i], n + i, maxima[i]);
                    if (sums[i] <= 0 || !isfinite(sums[i])) {
                        a->status[part] = DECODER_BLOCK_BLOCK_NUMERIC;
                        return;
                    }
                }
                for (int i = 0; i < 8; i += 2) {
                    float *att0 = a->att + index + (size_t)i * DECODER_BLOCK_HIDDEN;
                    decoder_block_av_pair(a->value, a->fresh_value, a->n_old, n + i, offset,
                                          scores[i], scores[i + 1], att0,
                                          att0 + DECODER_BLOCK_HIDDEN, a->prefetch);
                }
                for (int i = 0; i < 8; ++i) {
                    float *att = a->att + index + (size_t)i * DECODER_BLOCK_HIDDEN;
                    decoder_block_attn_normalize(a, part, att, sums[i]);
                }
            }
        }
        float *quad_extra = a->quad_score ? a->quad_score + part * 3 * DECODER_BLOCK_BATCH
                                           : a->oct_score ? a->oct_score + part * 7 * DECODER_BLOCK_BATCH
                                                          : NULL;
        if (quad_extra) {
            float *extra = quad_extra;
            float *score1 = extra;
            float *score2 = extra + DECODER_BLOCK_BATCH;
            float *score3 = extra + 2 * DECODER_BLOCK_BATCH;
            for (; row + 3 < rows; row += 4) {
                const unsigned n = a->n + row;
                const size_t index = (size_t)row * DECODER_BLOCK_HIDDEN + h * DECODER_BLOCK_HEAD;
                float max[4];
                decoder_block_qk_quad(a->query + index, a->key, a->fresh_key, a->n_old, n, offset,
                                      score, score1, score2, score3, max, a->prefetch);
                const float sum0 = decoder_block_softmax_weights(a, part, score, n, max[0]);
                const float sum1 = decoder_block_softmax_weights(a, part, score1, n + 1, max[1]);
                const float sum2 = decoder_block_softmax_weights(a, part, score2, n + 2, max[2]);
                const float sum3 = decoder_block_softmax_weights(a, part, score3, n + 3, max[3]);
                if (sum0 <= 0 || !isfinite(sum0) || sum1 <= 0 || !isfinite(sum1) ||
                    sum2 <= 0 || !isfinite(sum2) || sum3 <= 0 || !isfinite(sum3)) {
                    a->status[part] = DECODER_BLOCK_BLOCK_NUMERIC;
                    return;
                }
                float *att0 = a->att + index, *att1 = att0 + DECODER_BLOCK_HIDDEN;
                float *att2 = att1 + DECODER_BLOCK_HIDDEN, *att3 = att2 + DECODER_BLOCK_HIDDEN;
                decoder_block_av_pair(a->value, a->fresh_value, a->n_old, n, offset,
                                      score, score1, att0, att1, a->prefetch);
                decoder_block_av_pair(a->value, a->fresh_value, a->n_old, n + 2, offset,
                                      score2, score3, att2, att3, a->prefetch);
                decoder_block_attn_normalize(a, part, att0, sum0);
                decoder_block_attn_normalize(a, part, att1, sum1);
                decoder_block_attn_normalize(a, part, att2, sum2);
                decoder_block_attn_normalize(a, part, att3, sum3);
            }
        }
        float *second_score = a->pair_score ? a->pair_score + part * DECODER_BLOCK_BATCH
                                             : a->oct_score ? a->oct_score + part * 7 * DECODER_BLOCK_BATCH
                                                            : NULL;
        if (second_score) {
            for (; row + 1 < rows; row += 2) {
                const unsigned n = a->n + row;
                const size_t index = (size_t)row * DECODER_BLOCK_HIDDEN + h * DECODER_BLOCK_HEAD;
                float max[2];
                decoder_block_qk_pair(a->query + index, a->query + index + DECODER_BLOCK_HIDDEN,
                                      a->key, a->fresh_key, a->n_old, n, offset, score, second_score, max, a->prefetch);
                const float sum0 = decoder_block_softmax_weights(a, part, score, n, max[0]);
                const float sum1 = decoder_block_softmax_weights(a, part, second_score, n + 1, max[1]);
                if (sum0 <= 0 || !isfinite(sum0) || sum1 <= 0 || !isfinite(sum1)) {
                    a->status[part] = DECODER_BLOCK_BLOCK_NUMERIC;
                    return;
                }
                float *att0 = a->att + index, *att1 = att0 + DECODER_BLOCK_HIDDEN;
                decoder_block_av_pair(a->value, a->fresh_value, a->n_old, n, offset,
                                      score, second_score, att0, att1, a->prefetch);
                decoder_block_attn_normalize(a, part, att0, sum0);
                decoder_block_attn_normalize(a, part, att1, sum1);
            }
        }
#endif
        for (; row < rows; ++row) {
            const unsigned n = a->n + row;
            const size_t index = (size_t)row * DECODER_BLOCK_HIDDEN + h * DECODER_BLOCK_HEAD;
            const float max = decoder_block_qk_hvx(a->query + index, a->key, a->fresh_key, a->n_old, n, offset,
                                                   score, a->prefetch);
            const float sum = decoder_block_softmax_weights(a, part, score, n, max);
            if (sum <= 0 || !isfinite(sum)) {
                a->status[part] = DECODER_BLOCK_BLOCK_NUMERIC;
                return;
            }
            float *att = a->att + index;
            decoder_block_av_hvx(a->value, a->fresh_value, a->n_old, n, offset, score, att, a->prefetch);
            decoder_block_attn_normalize(a, part, att, sum);
        }
    }
}
#endif
