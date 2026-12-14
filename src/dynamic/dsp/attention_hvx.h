// HVX QK and AV for one head. FP32 KV rows are 128 floats; a head reads 64 of them.
// Rows below n_old come from `old`, the rest from `fresh` (rows of the current call).
// Pointers query/att and both KV bases must be 128-byte aligned; offset is 0 or 64.
// Products and sums use qf32 with a tree reduction, so results are not bit-equal to scalar FP32.
// The kernels follow the device-probed 4-row grouping of dsp/block.c.
#ifndef QCS_DECODER_BLOCK_ATTN_HVX_H
#define QCS_DECODER_BLOCK_ATTN_HVX_H
#include "decoder_block.h"
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <string.h>

static inline const float *decoder_block_kv_row(const float *old, const float *fresh, unsigned n_old,
                                     unsigned p, unsigned offset) {
    return (p < n_old ? old + p * 128 : fresh + (p - n_old) * 128) + offset;
}

// Prefetches rows p..p+3 when all four exist in the same segment.
static inline void decoder_block_prefetch4(const float *old, const float *fresh, unsigned n_old,
                                unsigned n, unsigned p, unsigned offset) {
    if (p + 4 <= n_old || (p >= n_old && p + 4 <= n)) {
        // stride 512 bytes, width 256 bytes, height 4 rows
        Q6_l2fetch_AP((void *)decoder_block_kv_row(old, fresh, n_old, p, offset),
                      HEXAGON_V64_CREATE_H(0, 512, 256, 4));
    }
}

static inline float decoder_block_hsum_qf32(HVX_Vector v) {
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_valign_VVR(v, v, 64));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_valign_VVR(v, v, 32));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_valign_VVR(v, v, 16));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_valign_VVR(v, v, 8));
    v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_V_valign_VVR(v, v, 4));
    const int bits = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(v), 0);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float decoder_block_qk_vectors(HVX_Vector q0, HVX_Vector q1, HVX_Vector k0, HVX_Vector k1) {
    return decoder_block_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(q0, k0),
                                                 Q6_Vqf32_vmpy_VsfVsf(q1, k1))) * 0.125f;
}

static inline float decoder_block_qk_row(HVX_Vector q0, HVX_Vector q1, const float *k) {
    const HVX_Vector *v = (const HVX_Vector *)k;
    return decoder_block_qk_vectors(q0, q1, v[0], v[1]);
}

// Writes score[0..n) and returns their maximum under the scalar path's comparison.
static __attribute__((noinline)) float decoder_block_qk_hvx(const float *query, const float *old,
        const float *fresh, unsigned n_old, unsigned n, unsigned offset, float *score,
        int prefetch) {
    const HVX_Vector q0 = ((const HVX_Vector *)query)[0], q1 = ((const HVX_Vector *)query)[1];
    float max = -1e30f;
    unsigned p = 0;
    for (; p + 4 <= n; p += 4) {
        if (prefetch) decoder_block_prefetch4(old, fresh, n_old, n, p + 8, offset);
        const float s0 = decoder_block_qk_row(q0, q1, decoder_block_kv_row(old, fresh, n_old, p, offset));
        const float s1 = decoder_block_qk_row(q0, q1, decoder_block_kv_row(old, fresh, n_old, p + 1, offset));
        const float s2 = decoder_block_qk_row(q0, q1, decoder_block_kv_row(old, fresh, n_old, p + 2, offset));
        const float s3 = decoder_block_qk_row(q0, q1, decoder_block_kv_row(old, fresh, n_old, p + 3, offset));
        score[p] = s0;
        score[p + 1] = s1;
        score[p + 2] = s2;
        score[p + 3] = s3;
        if (s0 > max) max = s0;
        if (s1 > max) max = s1;
        if (s2 > max) max = s2;
        if (s3 > max) max = s3;
    }
    for (; p < n; ++p) {
        score[p] = decoder_block_qk_row(q0, q1, decoder_block_kv_row(old, fresh, n_old, p, offset));
        if (score[p] > max) max = score[p];
    }
    return max;
}

static inline void decoder_block_av_vectors(HVX_Vector *lo, HVX_Vector *hi, float weight, HVX_Vector v0, HVX_Vector v1) {
    int bits;
    memcpy(&bits, &weight, 4);
    const HVX_Vector w = Q6_V_vsplat_R(bits);
    *lo = Q6_Vqf32_vadd_Vqf32Vqf32(*lo, Q6_Vqf32_vmpy_VsfVsf(w, v0));
    *hi = Q6_Vqf32_vadd_Vqf32Vqf32(*hi, Q6_Vqf32_vmpy_VsfVsf(w, v1));
}

static inline void decoder_block_av_row(HVX_Vector *lo, HVX_Vector *hi, float weight, const float *value) {
    const HVX_Vector *v = (const HVX_Vector *)value;
    decoder_block_av_vectors(lo, hi, weight, v[0], v[1]);
}

// att[64] = sum over p of score[p] * value[p]; the division by the softmax sum stays with the caller.
static __attribute__((noinline)) void decoder_block_av_hvx(const float *old, const float *fresh,
        unsigned n_old, unsigned n, unsigned offset, const float *score, float *att, int prefetch) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector z = Q6_Vqf32_vmpy_VsfVsf(zero, zero);
    HVX_Vector a0 = z, a1 = z, b0 = z, b1 = z, c0 = z, c1 = z, d0 = z, d1 = z;
    unsigned p = 0;
    for (; p + 4 <= n; p += 4) {
        if (prefetch) decoder_block_prefetch4(old, fresh, n_old, n, p + 8, offset);
        decoder_block_av_row(&a0, &a1, score[p], decoder_block_kv_row(old, fresh, n_old, p, offset));
        decoder_block_av_row(&b0, &b1, score[p + 1], decoder_block_kv_row(old, fresh, n_old, p + 1, offset));
        decoder_block_av_row(&c0, &c1, score[p + 2], decoder_block_kv_row(old, fresh, n_old, p + 2, offset));
        decoder_block_av_row(&d0, &d1, score[p + 3], decoder_block_kv_row(old, fresh, n_old, p + 3, offset));
    }
    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a0, b0), Q6_Vqf32_vadd_Vqf32Vqf32(c0, d0));
    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a1, b1), Q6_Vqf32_vadd_Vqf32Vqf32(c1, d1));
    for (; p < n; ++p) decoder_block_av_row(&a0, &a1, score[p], decoder_block_kv_row(old, fresh, n_old, p, offset));
    ((HVX_Vector *)att)[0] = Q6_Vsf_equals_Vqf32(a0);
    ((HVX_Vector *)att)[1] = Q6_Vsf_equals_Vqf32(a1);
}

#ifdef DECODER_BLOCK_T512_ATTN
// Consecutive query rows share the K loads for their common causal prefix.
static __attribute__((noinline)) void decoder_block_qk_pair(const float *query0, const float *query1,
        const float *old, const float *fresh, unsigned n_old, unsigned n, unsigned offset,
        float *score0, float *score1, float *maxima, int prefetch) {
    const HVX_Vector *a = (const HVX_Vector *)query0, *b = (const HVX_Vector *)query1;
    const HVX_Vector a0 = a[0], a1 = a[1], b0 = b[0], b1 = b[1];
    float max0 = -1e30f, max1 = -1e30f;
    for (unsigned p = 0; p < n; ++p) {
        if (prefetch && !(p % 4)) decoder_block_prefetch4(old, fresh, n_old, n + 1, p + 8, offset);
        const HVX_Vector *k = (const HVX_Vector *)decoder_block_kv_row(old, fresh, n_old, p, offset);
        const HVX_Vector k0 = k[0], k1 = k[1];
        const float s0 = decoder_block_qk_vectors(a0, a1, k0, k1);
        const float s1 = decoder_block_qk_vectors(b0, b1, k0, k1);
        score0[p] = s0;
        score1[p] = s1;
        if (s0 > max0) max0 = s0;
        if (s1 > max1) max1 = s1;
    }
    score1[n] = decoder_block_qk_row(b0, b1, decoder_block_kv_row(old, fresh, n_old, n, offset));
    maxima[0] = max0;
    maxima[1] = score1[n] > max1 ? score1[n] : max1;
}

// Four consecutive query rows share each K load across their common causal prefix. The per-query
// dot products and maximum comparisons stay in the same row order as decoder_block_qk_hvx.
static __attribute__((noinline)) void decoder_block_qk_quad(const float *query,
        const float *old, const float *fresh, unsigned n_old, unsigned n, unsigned offset,
        float *score0, float *score1, float *score2, float *score3, float *maxima, int prefetch) {
    const HVX_Vector *q0 = (const HVX_Vector *)query;
    const HVX_Vector *q1 = (const HVX_Vector *)(query + DECODER_BLOCK_HIDDEN);
    const HVX_Vector *q2 = (const HVX_Vector *)(query + 2 * DECODER_BLOCK_HIDDEN);
    const HVX_Vector *q3 = (const HVX_Vector *)(query + 3 * DECODER_BLOCK_HIDDEN);
    const HVX_Vector qa0 = q0[0], qa1 = q0[1], qb0 = q1[0], qb1 = q1[1];
    const HVX_Vector qc0 = q2[0], qc1 = q2[1], qd0 = q3[0], qd1 = q3[1];
    float max0 = -1e30f, max1 = -1e30f, max2 = -1e30f, max3 = -1e30f;
    for (unsigned p = 0; p < n; ++p) {
        if (prefetch && !(p % 4)) decoder_block_prefetch4(old, fresh, n_old, n + 3, p + 8, offset);
        const HVX_Vector *k = (const HVX_Vector *)decoder_block_kv_row(old, fresh, n_old, p, offset);
        const HVX_Vector k0 = k[0], k1 = k[1];
        const float s0 = decoder_block_qk_vectors(qa0, qa1, k0, k1);
        const float s1 = decoder_block_qk_vectors(qb0, qb1, k0, k1);
        const float s2 = decoder_block_qk_vectors(qc0, qc1, k0, k1);
        const float s3 = decoder_block_qk_vectors(qd0, qd1, k0, k1);
        score0[p] = s0;
        score1[p] = s1;
        score2[p] = s2;
        score3[p] = s3;
        if (s0 > max0) max0 = s0;
        if (s1 > max1) max1 = s1;
        if (s2 > max2) max2 = s2;
        if (s3 > max3) max3 = s3;
    }
    for (unsigned p = n; p < n + 3; ++p) {
        const HVX_Vector *k = (const HVX_Vector *)decoder_block_kv_row(old, fresh, n_old, p, offset);
        const HVX_Vector k0 = k[0], k1 = k[1];
        if (p < n + 1) {
            score1[p] = decoder_block_qk_vectors(qb0, qb1, k0, k1);
            if (score1[p] > max1) max1 = score1[p];
        }
        if (p < n + 2) {
            score2[p] = decoder_block_qk_vectors(qc0, qc1, k0, k1);
            if (score2[p] > max2) max2 = score2[p];
        }
        score3[p] = decoder_block_qk_vectors(qd0, qd1, k0, k1);
        if (score3[p] > max3) max3 = score3[p];
    }
    maxima[0] = max0;
    maxima[1] = max1;
    maxima[2] = max2;
    maxima[3] = max3;
}

static inline void decoder_block_qk_store(HVX_Vector q0, HVX_Vector q1, HVX_Vector k0, HVX_Vector k1,
        float *score, unsigned p, float *max) {
    const float value = decoder_block_qk_vectors(q0, q1, k0, k1);
    score[p] = value;
    if (value > *max) *max = value;
}

// Eight consecutive query rows share each K load. Every dot product uses the same qf32 reduction as
// the row, pair and quad paths, and each query observes its scores and maximum comparisons in row order.
static __attribute__((noinline)) void decoder_block_qk_oct(const float *query,
        const float *old, const float *fresh, unsigned n_old, unsigned n, unsigned offset,
        float *score0, float *extra, float *maxima, int prefetch) {
    const HVX_Vector *q0 = (const HVX_Vector *)query;
    const HVX_Vector *q1 = (const HVX_Vector *)(query + DECODER_BLOCK_HIDDEN);
    const HVX_Vector *q2 = (const HVX_Vector *)(query + 2 * DECODER_BLOCK_HIDDEN);
    const HVX_Vector *q3 = (const HVX_Vector *)(query + 3 * DECODER_BLOCK_HIDDEN);
    const HVX_Vector *q4 = (const HVX_Vector *)(query + 4 * DECODER_BLOCK_HIDDEN);
    const HVX_Vector *q5 = (const HVX_Vector *)(query + 5 * DECODER_BLOCK_HIDDEN);
    const HVX_Vector *q6 = (const HVX_Vector *)(query + 6 * DECODER_BLOCK_HIDDEN);
    const HVX_Vector *q7 = (const HVX_Vector *)(query + 7 * DECODER_BLOCK_HIDDEN);
    const HVX_Vector qa0 = q0[0], qa1 = q0[1], qb0 = q1[0], qb1 = q1[1];
    const HVX_Vector qc0 = q2[0], qc1 = q2[1], qd0 = q3[0], qd1 = q3[1];
    const HVX_Vector qe0 = q4[0], qe1 = q4[1], qf0 = q5[0], qf1 = q5[1];
    const HVX_Vector qg0 = q6[0], qg1 = q6[1], qh0 = q7[0], qh1 = q7[1];
    float *score1 = extra, *score2 = extra + DECODER_BLOCK_BATCH;
    float *score3 = score2 + DECODER_BLOCK_BATCH, *score4 = score3 + DECODER_BLOCK_BATCH;
    float *score5 = score4 + DECODER_BLOCK_BATCH, *score6 = score5 + DECODER_BLOCK_BATCH;
    float *score7 = score6 + DECODER_BLOCK_BATCH;
    float max0 = -1e30f, max1 = -1e30f, max2 = -1e30f, max3 = -1e30f;
    float max4 = -1e30f, max5 = -1e30f, max6 = -1e30f, max7 = -1e30f;
    for (unsigned p = 0; p < n; ++p) {
        if (prefetch && !(p % 4)) decoder_block_prefetch4(old, fresh, n_old, n + 7, p + 8, offset);
        const HVX_Vector *k = (const HVX_Vector *)decoder_block_kv_row(old, fresh, n_old, p, offset);
        const HVX_Vector k0 = k[0], k1 = k[1];
        decoder_block_qk_store(qa0, qa1, k0, k1, score0, p, &max0);
        decoder_block_qk_store(qb0, qb1, k0, k1, score1, p, &max1);
        decoder_block_qk_store(qc0, qc1, k0, k1, score2, p, &max2);
        decoder_block_qk_store(qd0, qd1, k0, k1, score3, p, &max3);
        decoder_block_qk_store(qe0, qe1, k0, k1, score4, p, &max4);
        decoder_block_qk_store(qf0, qf1, k0, k1, score5, p, &max5);
        decoder_block_qk_store(qg0, qg1, k0, k1, score6, p, &max6);
        decoder_block_qk_store(qh0, qh1, k0, k1, score7, p, &max7);
    }
#define QK_OCT_TAIL(P, Q0, Q1, SCORE, MAX) do { \
        const HVX_Vector *k_ = (const HVX_Vector *)decoder_block_kv_row(old, fresh, n_old, (P), offset); \
        decoder_block_qk_store((Q0), (Q1), k_[0], k_[1], (SCORE), (P), &(MAX)); \
    } while (0)
    QK_OCT_TAIL(n, qb0, qb1, score1, max1);
    QK_OCT_TAIL(n, qc0, qc1, score2, max2); QK_OCT_TAIL(n + 1, qc0, qc1, score2, max2);
    QK_OCT_TAIL(n, qd0, qd1, score3, max3); QK_OCT_TAIL(n + 1, qd0, qd1, score3, max3);
    QK_OCT_TAIL(n + 2, qd0, qd1, score3, max3);
    QK_OCT_TAIL(n, qe0, qe1, score4, max4); QK_OCT_TAIL(n + 1, qe0, qe1, score4, max4);
    QK_OCT_TAIL(n + 2, qe0, qe1, score4, max4); QK_OCT_TAIL(n + 3, qe0, qe1, score4, max4);
    QK_OCT_TAIL(n, qf0, qf1, score5, max5); QK_OCT_TAIL(n + 1, qf0, qf1, score5, max5);
    QK_OCT_TAIL(n + 2, qf0, qf1, score5, max5); QK_OCT_TAIL(n + 3, qf0, qf1, score5, max5);
    QK_OCT_TAIL(n + 4, qf0, qf1, score5, max5);
    QK_OCT_TAIL(n, qg0, qg1, score6, max6); QK_OCT_TAIL(n + 1, qg0, qg1, score6, max6);
    QK_OCT_TAIL(n + 2, qg0, qg1, score6, max6); QK_OCT_TAIL(n + 3, qg0, qg1, score6, max6);
    QK_OCT_TAIL(n + 4, qg0, qg1, score6, max6); QK_OCT_TAIL(n + 5, qg0, qg1, score6, max6);
    QK_OCT_TAIL(n, qh0, qh1, score7, max7); QK_OCT_TAIL(n + 1, qh0, qh1, score7, max7);
    QK_OCT_TAIL(n + 2, qh0, qh1, score7, max7); QK_OCT_TAIL(n + 3, qh0, qh1, score7, max7);
    QK_OCT_TAIL(n + 4, qh0, qh1, score7, max7); QK_OCT_TAIL(n + 5, qh0, qh1, score7, max7);
    QK_OCT_TAIL(n + 6, qh0, qh1, score7, max7);
#undef QK_OCT_TAIL
    maxima[0] = max0; maxima[1] = max1; maxima[2] = max2; maxima[3] = max3;
    maxima[4] = max4; maxima[5] = max5; maxima[6] = max6; maxima[7] = max7;
}

static inline void decoder_block_av_finish(HVX_Vector a[4][2], const float *old, const float *fresh,
        unsigned n_old, unsigned n, unsigned offset, const float *score, float *att) {
    HVX_Vector lo = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a[0][0], a[1][0]),
                                              Q6_Vqf32_vadd_Vqf32Vqf32(a[2][0], a[3][0]));
    HVX_Vector hi = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a[0][1], a[1][1]),
                                              Q6_Vqf32_vadd_Vqf32Vqf32(a[2][1], a[3][1]));
    for (unsigned p = n & ~3u; p < n; ++p)
        decoder_block_av_row(&lo, &hi, score[p], decoder_block_kv_row(old, fresh, n_old, p, offset));
    ((HVX_Vector *)att)[0] = Q6_Vsf_equals_Vqf32(lo);
    ((HVX_Vector *)att)[1] = Q6_Vsf_equals_Vqf32(hi);
}

// Keep four accumulators for each query and reduce in the original order before its scalar-length tail.
static __attribute__((noinline)) void decoder_block_av_pair(const float *old, const float *fresh,
        unsigned n_old, unsigned n, unsigned offset, const float *score0, const float *score1,
        float *att0, float *att1, int prefetch) {
    const HVX_Vector zero = Q6_V_vzero(), z = Q6_Vqf32_vmpy_VsfVsf(zero, zero);
    HVX_Vector a[4][2] = {{z, z}, {z, z}, {z, z}, {z, z}};
    HVX_Vector b[4][2] = {{z, z}, {z, z}, {z, z}, {z, z}};
    unsigned p = 0;
    for (; p + 4 <= n; p += 4) {
        if (prefetch) decoder_block_prefetch4(old, fresh, n_old, n + 1, p + 8, offset);
#pragma clang loop unroll(full)
        for (unsigned lane = 0; lane < 4; ++lane) {
            const HVX_Vector *v = (const HVX_Vector *)decoder_block_kv_row(old, fresh, n_old, p + lane, offset);
            const HVX_Vector v0 = v[0], v1 = v[1];
            decoder_block_av_vectors(&a[lane][0], &a[lane][1], score0[p + lane], v0, v1);
            decoder_block_av_vectors(&b[lane][0], &b[lane][1], score1[p + lane], v0, v1);
        }
    }
    if (p + 4 == n + 1)
        for (unsigned lane = 0; lane < 4; ++lane)
            decoder_block_av_row(&b[lane][0], &b[lane][1], score1[p + lane],
                                 decoder_block_kv_row(old, fresh, n_old, p + lane, offset));
    decoder_block_av_finish(a, old, fresh, n_old, n, offset, score0, att0);
    decoder_block_av_finish(b, old, fresh, n_old, n + 1, offset, score1, att1);
}
#endif
#endif
