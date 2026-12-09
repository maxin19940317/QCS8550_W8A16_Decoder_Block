// HVX QK and AV for one head. FP32 KV rows are 128 floats; a head reads 64 of them.
// Rows below n_old come from `old`, the rest from `fresh` (rows of the current call).
// Pointers query/att and both KV bases must be 128-byte aligned; offset is 0 or 64.
// Products and sums use qf32 with a tree reduction, so results are not bit-equal to scalar FP32.
// The kernels follow the device-probed 4-row grouping of dsp/block.c.
#ifndef QCS_DECODER_BLOCK_ATTN_HVX_H
#define QCS_DECODER_BLOCK_ATTN_HVX_H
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

static inline float decoder_block_qk_row(HVX_Vector q0, HVX_Vector q1, const float *k) {
    const HVX_Vector *v = (const HVX_Vector *)k;
    return decoder_block_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(q0, v[0]),
                                                 Q6_Vqf32_vmpy_VsfVsf(q1, v[1]))) * 0.125f;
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

static inline void decoder_block_av_row(HVX_Vector *lo, HVX_Vector *hi, float weight, const float *value) {
    const HVX_Vector *v = (const HVX_Vector *)value;
    int bits;
    memcpy(&bits, &weight, 4);
    const HVX_Vector w = Q6_V_vsplat_R(bits);
    *lo = Q6_Vqf32_vadd_Vqf32Vqf32(*lo, Q6_Vqf32_vmpy_VsfVsf(w, v[0]));
    *hi = Q6_Vqf32_vadd_Vqf32Vqf32(*hi, Q6_Vqf32_vmpy_VsfVsf(w, v[1]));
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
#endif
