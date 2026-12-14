// Experimental SwiGLU paths using Qualcomm's HVX array math library.
#ifndef QCS_DECODER_BLOCK_SWIGLU_HVX_H
#define QCS_DECODER_BLOCK_SWIGLU_HVX_H
#include <qhmath_hvx/qhmath_hvx.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <stdint.h>

enum { SWIGLU_EXP_TICKS, SWIGLU_FINISH_TICKS, SWIGLU_QUANT_TICKS, SWIGLU_TICK_COUNT };
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
#include <HAP_perf.h>
static inline uint64_t decoder_swiglu_stamp(const uint64_t *ticks) {
    return ticks ? HAP_perf_get_qtimer_count() : 0;
}
static inline void decoder_swiglu_lap(uint64_t *ticks, int segment, uint64_t started) {
    if (ticks) ticks[segment] += HAP_perf_get_qtimer_count() - started;
}
#else
static inline uint64_t decoder_swiglu_stamp(const uint64_t *ticks) { (void)ticks; return 0; }
static inline void decoder_swiglu_lap(uint64_t *ticks, int segment, uint64_t started) {
    (void)ticks;
    (void)segment;
    (void)started;
}
#endif

// Prepare -z and keep extremes on the existing exponential/scalar finish path.
static int decoder_swiglu_prepare_recip(const float *z, const float *u, float *neg, int n) {
    const HVX_Vector sign = Q6_V_vsplat_R((int)0x80000000u), abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector gate_limit = Q6_V_vsplat_R(0x42000000), up_limit = Q6_V_vsplat_R(0x7b800000);
    HVX_VectorPred outside = Q6_Q_vcmp_eq_VwVw(sign, abs_mask);
    for (int i = 0; i < n; i += 32) {
        const HVX_Vector v = *(const HVX_Vector *)(z + i);
        const HVX_Vector up = *(const HVX_Vector *)(u + i);
        outside = Q6_Q_or_QQ(outside, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(v, abs_mask), gate_limit));
        outside = Q6_Q_or_QQ(outside, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(up, abs_mask), up_limit));
        *(HVX_Vector *)(neg + i) = Q6_V_vxor_VV(v, sign);
    }
    uint32_t lanes[32] __attribute__((aligned(128)));
    *(HVX_Vector *)lanes = Q6_V_vmux_QVV(outside, Q6_V_vsplat_R(1), Q6_V_vzero());
    for (int i = 0; i < 32; ++i)
        if (lanes[i]) return 0;
    return 1;
}

static int decoder_block_swiglu_hvx(float *z, const float *u, int n,
                                    float *scratch, int scratch_count, int reciprocal, uint64_t *ticks) {
    if (n < 0 || scratch_count < 32 || (n & 31) || (scratch_count & 31)) return -1;
    const int use_reciprocal = reciprocal && scratch_count >= 64 &&
        !(((uintptr_t)z | (uintptr_t)u | (uintptr_t)scratch) & 127);
    const int stride = use_reciprocal ? (scratch_count / 2) & ~31 : scratch_count;
    for (int begin = 0; begin < n; begin += stride) {
        const int left = n - begin;
        const int count = left < stride ? left : stride;
        float *gate = z + begin;
        const uint64_t exp_start = decoder_swiglu_stamp(ticks);
        if (use_reciprocal && decoder_swiglu_prepare_recip(gate, u + begin, scratch, count)) {
            float *denom = scratch + stride;
            const int exp_status = qhmath_hvx_exp_af(scratch, denom, (uint32_t)count);
            if (exp_status) return exp_status;
            decoder_swiglu_lap(ticks, SWIGLU_EXP_TICKS, exp_start);
            const uint64_t finish_start = decoder_swiglu_stamp(ticks);
            const HVX_Vector one = Q6_V_vsplat_R(0x3f800000);
            for (int i = 0; i < count; i += 32) {
                HVX_Vector *v = (HVX_Vector *)(denom + i);
                *v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(one, *v));
            }
            const int inv_status = qhmath_hvx_inv_af(denom, scratch, (uint32_t)count);
            if (inv_status) return inv_status;
            const HVX_Vector two = Q6_Vqf32_vadd_VsfVsf(one, one);
            for (int i = 0; i < count; i += 32) {
                HVX_Vector *g = (HVX_Vector *)(gate + i);
                const HVX_Vector inv = *(const HVX_Vector *)(scratch + i);
                const HVX_Vector den = *(const HVX_Vector *)(denom + i);
                const HVX_Vector up = *(const HVX_Vector *)(u + begin + i);
                // Refine the library reciprocal with r <- r * (2 - d*r).
                const HVX_Vector correction = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vsub_Vqf32Vqf32(two, Q6_Vqf32_vmpy_VsfVsf(den, inv)));
                const HVX_Vector refined = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(inv, correction));
                const HVX_Vector silu = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*g, refined));
                *g = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(silu, up));
            }
            decoder_swiglu_lap(ticks, SWIGLU_FINISH_TICKS, finish_start);
            continue;
        }
        for (int i = 0; i < count; ++i) gate[i] = -gate[i];
        const int status = qhmath_hvx_exp_af(gate, scratch, (uint32_t)count);
        if (status) {
            for (int i = 0; i < count; ++i) gate[i] = -gate[i];
            return status;
        }
        decoder_swiglu_lap(ticks, SWIGLU_EXP_TICKS, exp_start);
        const uint64_t finish_start = decoder_swiglu_stamp(ticks);
        for (int i = 0; i < count; ++i) {
            const float original = -gate[i];
            gate[i] = original / (1.0f + scratch[i]) * u[begin + i];
        }
        decoder_swiglu_lap(ticks, SWIGLU_FINISH_TICKS, finish_start);
    }
    return 0;
}
#endif
