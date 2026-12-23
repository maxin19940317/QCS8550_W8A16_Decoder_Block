// FIXED_MUTATION builds exist only so the tests can show that they detect a missing rule.
#include "fixed_kernels.h"
#include "fixed_profile.h"
#include <float.h>
#ifdef DECODER_BLOCK_FIXED_ROPE_MUL_CACHE
#include "decoder_block.h"
#endif
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef __HVX__
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

#ifdef DECODER_BLOCK_PROFILE
uint64_t fixed_ticks[FIXED_SEGMENT_COUNT], fixed_mark;
#endif

static uint16_t clamp16(int64_t code) {
    return (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
}

#ifdef DECODER_BLOCK_FIXED_T512_INPUT_HVX
int fixed_input_finite_hvx(const float *input, size_t count) {
#ifdef __HVX__
    while (count && ((uintptr_t)input & 127)) {
        if (!isfinite(*input++)) return 0;
        --count;
    }
    const HVX_Vector exponent = Q6_V_vsplat_R(0x7f800000);
    const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1);
    HVX_Vector bad = zero;
    while (count >= 32) {
        const HVX_Vector bits = Q6_V_vand_VV(*(const HVX_Vector *)input, exponent);
        bad = Q6_V_vor_VV(bad, Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(bits, exponent), one, zero));
        input += 32;
        count -= 32;
    }
    uint32_t lanes[32] __attribute__((aligned(128)));
    *(HVX_Vector *)lanes = bad;
    for (size_t lane = 0; lane < 32; ++lane)
        if (lanes[lane]) return 0;
#endif
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(input[i])) return 0;
    return 1;
}
#endif

#ifndef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
struct fixed_input_range { float low, span; };
static
#endif
int fixed_input_range_prepare(struct fixed_encoding out, struct fixed_input_range *range) {
    if (!isfinite(out.scale) || !(out.scale > 0.0) || out.offset > 0 || out.offset < -65535) return -1;
    const float low = (float)(out.offset * out.scale);
    const double high = ((int64_t)65535 + out.offset) * out.scale;
    const float span = (float)high - low;
    if (!isfinite(low) || !isfinite(high) || !isfinite(span) || !(span > 0.0f)) return -1;
    *range = (struct fixed_input_range){low, span};
    return 0;
}

#ifndef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
static
#endif
void fixed_input_encode_finite(const float *input, size_t count, struct fixed_input_range range,
                               struct fixed_encoding out, uint16_t *codes) {
#ifdef FIXED_HOST_INPUT_MUTATION
    (void)range;
#else
    (void)out;
#endif
#if defined(DECODER_BLOCK_FIXED_T512_INPUT_ENCODE_HVX) && defined(__HVX__) && !defined(FIXED_HOST_INPUT_MUTATION)
    const float inv_span = (float)(65535.0 / (double)range.span);
    /* Bound operands before qf32 arithmetic, not after a saturated result.
     * These sufficient bounds also cover the magnitude/guard computation. */
    const float abs_low = fabsf(range.low);
    const int normal_domain = inv_span >= 0x1p-32f && inv_span <= 0x1p32f &&
                              (!range.low || (abs_low >= 0x1p-32f && abs_low <= 0x1p32f));
    if (normal_domain) {
        int bits;
        memcpy(&bits, &range.low, sizeof bits); const HVX_Vector vlow = Q6_V_vsplat_R(bits);
        memcpy(&bits, &inv_span, sizeof bits); const HVX_Vector vinv = Q6_V_vsplat_R(bits);
        const float half_f = 0.5f, limit_f = 65535.0f;
        memcpy(&bits, &half_f, sizeof bits); const HVX_Vector vhalf = Q6_V_vsplat_R(bits);
        memcpy(&bits, &limit_f, sizeof bits); const HVX_Vector vlimit = Q6_V_vsplat_R(bits);
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_NATIVE_QF32
        /* Explicit opt-in hardware-native HVX qf32 input encode (0 guards, 0 fallback, 64 floats/iter).
         * Compute vx * (1/out.scale) + (-out.offset + 0.5f) directly to avoid (vx - vlow) cancellation
         * on small normal-token activations under large BOS-dominated input ranges. */
        const float inv_s = (float)(1.0 / out.scale);
        const float bias_f = (float)(-out.offset) + 0.5f;
        int b_inv, b_bias;
        memcpy(&b_inv, &inv_s, sizeof b_inv);
        memcpy(&b_bias, &bias_f, sizeof b_bias);
        const HVX_Vector vinv_s = Q6_V_vsplat_R(b_inv);
        const HVX_Vector vbias = Q6_V_vsplat_R(b_bias);
        const HVX_Vector zero = Q6_V_vzero();
        (void)vlow; (void)vinv; (void)vhalf;
        size_t i = 0;
        for (; i + 64 <= count; i += 64) {
            HVX_Vector vx0, vx1;
            memcpy(&vx0, input + i, sizeof vx0);
            memcpy(&vx1, input + i + 32, sizeof vx1);
            const HVX_Vector e0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(vx0, vinv_s), vbias));
            const HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(e0, zero), vlimit));
            const HVX_Vector e1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(vx1, vinv_s), vbias));
            const HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(e1, zero), vlimit));
            const HVX_Vector packed = Q6_Vuh_vpack_VwVw_sat(i1, i0);
            memcpy(codes + i, &packed, sizeof packed);
        }
        for (; i < count; ++i) {
            float e = input[i] * inv_s + bias_f;
            if (e < 0.0f) e = 0.0f;
            if (e > 65535.0f) e = 65535.0f;
            codes[i] = (uint16_t)(int32_t)e;
        }
        return;
#else
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD
        const float one_f_s = 1.0f, es_s = 0x1.8p-20f, ef_s = 0x1p-12f, eh_s = 0x1p-6f, ec_s = 0.25f;
        memcpy(&bits, &one_f_s, sizeof bits); const HVX_Vector vone_f = Q6_V_vsplat_R(bits);
        memcpy(&bits, &es_s, sizeof bits); const HVX_Vector verr_scale = Q6_V_vsplat_R(bits);
        memcpy(&bits, &ef_s, sizeof bits); const HVX_Vector verr_floor = Q6_V_vsplat_R(bits);
        memcpy(&bits, &eh_s, sizeof bits); const HVX_Vector verr_hi_floor = Q6_V_vsplat_R(bits);
        memcpy(&bits, &ec_s, sizeof bits); const HVX_Vector verr_cap = Q6_V_vsplat_R(bits);
#else
        const float lo_m = 0.125f, hi_m = 0.875f, hi_b = 65534.875f, mag_f = 131072.0f;
        memcpy(&bits, &lo_m, sizeof bits); const HVX_Vector vlo_m = Q6_V_vsplat_R(bits);
        memcpy(&bits, &hi_m, sizeof bits); const HVX_Vector vhi_m = Q6_V_vsplat_R(bits);
        memcpy(&bits, &hi_b, sizeof bits); const HVX_Vector vhi_b = Q6_V_vsplat_R(bits);
        memcpy(&bits, &mag_f, sizeof bits); const HVX_Vector vmag = Q6_V_vsplat_R(bits);
#endif
        const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1), abs_mask = Q6_V_vsplat_R(0x7fffffff);
        const HVX_Vector vabs_low = Q6_V_vand_VV(vlow, abs_mask);
        const HVX_Vector domain_min_bits = Q6_V_vsplat_R(0x2f800000); /* 2^-32 */
        const HVX_Vector domain_max_bits = Q6_V_vsplat_R(0x4f800000); /* 2^32 */
        size_t i = 0;
        for (; i + 32 <= count; i += 32) {
            HVX_Vector vx;
            memcpy(&vx, input + i, sizeof vx);
            const HVX_Vector abs_bits = Q6_V_vand_VV(vx, abs_mask);
            const HVX_VectorPred input_domain = Q6_Q_or_QQ(
                Q6_Q_vcmp_eq_VwVw(abs_bits, zero),
                Q6_Q_and_QQ(Q6_Q_not_Q(Q6_Q_vcmp_gt_VuwVuw(domain_min_bits, abs_bits)),
                            Q6_Q_not_Q(Q6_Q_vcmp_gt_VuwVuw(abs_bits, domain_max_bits))));
            /* Invalid finite inputs still use their original values in fallback. */
            vx = Q6_V_vmux_QVV(input_domain, vx, zero);
            const HVX_Vector diff = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vx, vlow));
            const HVX_Vector scaled = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(diff, vinv));
            const HVX_Vector estimate = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(scaled, vhalf));
            const HVX_Vector clamped = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(estimate, zero), vlimit);
            const HVX_Vector integer = Q6_Vw_equals_Vsf(clamped);
            const HVX_Vector fractional = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vsub_VsfVsf(estimate, Q6_Vsf_equals_Vw(integer)));
            const HVX_Vector vabs_x = Q6_V_vand_VV(vx, abs_mask);
            const HVX_Vector mag_sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vabs_x, vabs_low));
            const HVX_Vector mag_scaled = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(mag_sum, vinv));
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD
            const HVX_Vector err = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(mag_scaled, verr_scale)), verr_floor));
            const HVX_Vector err_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(err, verr_hi_floor));
            const HVX_Vector hi_frac = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vone_f, err));
            const HVX_Vector hi_lim = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vlimit, err_hi));
            const HVX_Vector sat_lo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(zero, err));
            const HVX_Vector sat_hi = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vlimit, err_hi));
            HVX_VectorPred interior = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(fractional, err),
                                                  Q6_Q_vcmp_gt_VsfVsf(hi_frac, fractional));
            interior = Q6_Q_and_QQ(interior, Q6_Q_vcmp_gt_VsfVsf(estimate, err));
            interior = Q6_Q_and_QQ(interior, Q6_Q_vcmp_gt_VsfVsf(hi_lim, estimate));
            const HVX_VectorPred sat_safe = Q6_Q_or_QQ(
                Q6_Q_vcmp_gt_VsfVsf(sat_lo, estimate), Q6_Q_vcmp_gt_VsfVsf(estimate, sat_hi));
            HVX_VectorPred safe = Q6_Q_and_QQ(
                Q6_Q_vcmp_gt_VsfVsf(verr_cap, err),
                Q6_Q_or_QQ(interior, sat_safe));
#else
            HVX_VectorPred safe = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(fractional, vlo_m),
                                              Q6_Q_vcmp_gt_VsfVsf(vhi_m, fractional));
            safe = Q6_Q_and_QQ(safe, Q6_Q_vcmp_gt_VsfVsf(estimate, vlo_m));
            safe = Q6_Q_and_QQ(safe, Q6_Q_vcmp_gt_VsfVsf(vhi_b, estimate));
            safe = Q6_Q_and_QQ(safe, Q6_Q_vcmp_gt_VsfVsf(vmag, mag_scaled));
#endif
            safe = Q6_Q_and_QQ(safe, input_domain);
            const HVX_Vector packed = Q6_Vuh_vpack_VwVw_sat(integer, integer);
            memcpy(codes + i, &packed, 32 * sizeof(*codes));
            HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(safe), -1);
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
            if (Q6_R_vextract_VR(bad, 0)) {
                int32_t flags[32] __attribute__((aligned(128)));
                *(HVX_Vector *)flags = Q6_V_vmux_QVV(safe, one, zero);
                for (size_t lane = 0; lane < 32; ++lane) {
                    if (!flags[lane]) {
                        const double code = floor(65535.0 * ((double)input[i + lane] - (double)range.low) / (double)range.span + 0.5);
                        codes[i + lane] = (uint16_t)(code < 0.0 ? 0 : code > 65535.0 ? 65535 : code);
                    }
                }
            }
        }
        for (; i < count; ++i) {
            const double code = floor(65535.0 * ((double)input[i] - (double)range.low) / (double)range.span + 0.5);
            codes[i] = (uint16_t)(code < 0.0 ? 0 : code > 65535.0 ? 65535 : code);
        }
        return;
#endif
    }
#endif
    for (size_t i = 0; i < count; ++i) {
#ifdef FIXED_HOST_INPUT_MUTATION
        const double code = floor((double)input[i] / out.scale - out.offset + 0.5);
#else
        const double code = floor(65535.0 * ((double)input[i] - (double)range.low) / (double)range.span + 0.5);
#endif
        codes[i] = (uint16_t)(code < 0.0 ? 0 : code > 65535.0 ? 65535 : code);
    }
}

static void encode_finite_strict(const float *input, size_t count, struct fixed_input_range range,
                                 struct fixed_encoding out, uint16_t *codes) {
    (void)out;
    for (size_t i = 0; i < count; ++i) {
#ifdef FIXED_HOST_INPUT_MUTATION
        const double code = floor((double)input[i] / out.scale - out.offset + 0.5);
#else
        const double code = floor(65535.0 * ((double)input[i] - (double)range.low) / (double)range.span + 0.5);
#endif
        codes[i] = (uint16_t)(code < 0.0 ? 0 : code > 65535.0 ? 65535 : code);
    }
}

static int encode_host_input(const float *input, size_t count, struct fixed_encoding out,
                              uint16_t *codes, int hvx) {
    struct fixed_input_range range;
    if (!input || !codes || !count || fixed_input_range_prepare(out, &range)) return -1;
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
    uint64_t input_check_mark = fixed_ticks_now();
#endif
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_HVX
    if (hvx) {
        if (!fixed_input_finite_hvx(input, count)) return -1;
    } else
#else
    (void)hvx;
#endif
    {
        for (size_t i = 0; i < count; ++i)
            if (!isfinite(input[i])) return -1;
    }
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
    fixed_ticks[FIXED_SEG_INPUT_CHECK] += fixed_ticks_now() - input_check_mark;
    input_check_mark = fixed_ticks_now();
#endif
    /* R16-P1-02: T1 decode calls fixed_encode_host_input (hvx=0) and stays on strict fp64
     * encoding so T512 native qf32 input encoding never leaks into T1. */
    if (hvx) {
        fixed_input_encode_finite(input, count, range, out, codes);
    } else {
        encode_finite_strict(input, count, range, out, codes);
    }
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
    fixed_ticks[FIXED_SEG_INPUT_ENCODE] += fixed_ticks_now() - input_check_mark;
#endif
    return 0;
}

int fixed_encode_host_input(const float *input, size_t count, struct fixed_encoding out, uint16_t *codes) {
    return encode_host_input(input, count, out, codes, 0);
}

#ifdef DECODER_BLOCK_FIXED_T512_INPUT_HVX
int fixed_encode_host_input_hvx(const float *input, size_t count, struct fixed_encoding out, uint16_t *codes) {
    return encode_host_input(input, count, out, codes, 1);
}
#endif

int32_t fixed_quantize(float real, struct fixed_encoding e, int32_t top) {
    const float value = roundf(real / (float)e.scale - (float)e.offset);
    return value < 0 ? 0 : value > (float)top ? top : (int32_t)value;
}

uint16_t fixed_product_code(int64_t product, int64_t weight_sum, int32_t input_offset, double multiplier,
                            struct fixed_encoding out) {
#if defined(FIXED_MUTATION) && FIXED_MUTATION == 1
    const int64_t acc = product + weight_sum * input_offset;
#else
    const int64_t acc = ((product >> 8) + ((weight_sum * input_offset + 127) >> 8)) * 256;
#endif
    const double value = (double)acc * multiplier;
    const double code = floor(floor(value * 256 + 0.5) / 256 + 0.5) - out.offset;
    return (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
}

static void fixed_matmul_impl(const int8_t *codes, const float *scales, const double *multipliers,
                              size_t rows, size_t width, const uint16_t *x, struct fixed_encoding in,
                              struct fixed_encoding out, uint16_t *y) {
    for (size_t n = 0; n < rows; ++n) {
        const int8_t *row = codes + n * width;
        int64_t product = 0, sum = 0;
        for (size_t k = 0; k < width; ++k) {
            product += (int32_t)row[k] * (int32_t)x[k];
            sum += row[k];
        }
        const double multiplier = multipliers ? multipliers[n] : (double)scales[n] * in.scale / out.scale;
#ifdef DECODER_BLOCK_FIXED_PROJ_FAST_CODE
        y[n] = fixed_product_code_fast(product, sum, in.offset, multiplier, out);
#else
        y[n] = fixed_product_code(product, sum, in.offset, multiplier, out);
#endif
    }
}

void fixed_matmul(const int8_t *codes, const float *scales, size_t rows, size_t width, const uint16_t *x,
                  struct fixed_encoding in, struct fixed_encoding out, uint16_t *y) {
    fixed_matmul_impl(codes, scales, NULL, rows, width, x, in, out, y);
}

void fixed_matmul_with_multipliers(const int8_t *codes, const float *scales, const double *multipliers,
                                   size_t rows, size_t width, const uint16_t *x, struct fixed_encoding in,
                                   struct fixed_encoding out, uint16_t *y) {
    fixed_matmul_impl(codes, scales, multipliers, rows, width, x, in, out, y);
}

void fixed_add(const uint16_t *a, struct fixed_encoding ea, const uint16_t *b, struct fixed_encoding eb, size_t period,
               size_t n, struct fixed_encoding out, uint16_t *y) {
    const double ma = ea.scale / out.scale, mb = eb.scale / out.scale;
    int exponent = 0;
    frexp(ma > mb ? ma : mb, &exponent);
    const int shift = 15 - exponent;  // Both multipliers keep 15 bits under the larger exponent.
    const int64_t ia = llround(ldexp(ma, shift)), ib = llround(ldexp(mb, shift));
#if defined(DECODER_BLOCK_FIXED_T512_ADD_HVX) && defined(__HVX__)
    if (period && shift >= 3 && shift <= 30 && ia >= 0 && ia <= 32768 && ib >= 0 && ib <= 32768 &&
        ea.offset >= -65535 && ea.offset <= 0 && eb.offset >= -65535 && eb.offset <= 0 &&
        out.offset >= -65535 && out.offset <= 0) {
        const HVX_Vector off_a = Q6_V_vsplat_R(ea.offset);
        const HVX_Vector off_b = Q6_V_vsplat_R(eb.offset);
        const HVX_Vector mult_a = Q6_V_vsplat_R((int)ia);
        const HVX_Vector mult_b = Q6_V_vsplat_R((int)ib);
        const HVX_Vector mask3 = Q6_V_vsplat_R(3);
        const HVX_Vector round_bias = Q6_V_vsplat_R(1 << (shift - 3));
        const HVX_Vector off_out = Q6_V_vsplat_R(-out.offset);
        const HVX_Vector zero = Q6_V_vzero();
        const HVX_Vector max_code = Q6_V_vsplat_R(65535);
        const int rshift = shift - 2;
        for (size_t base = 0; base < n; base += period) {
            const size_t chunk = n - base < period ? n - base : period;
            const uint16_t *ap = a + base;
            uint16_t *yp = y + base;
            size_t j = 0;
            for (; j + 64 <= chunk; j += 64) {
                HVX_Vector va, vb;
                memcpy(&va, ap + j, sizeof va);
                memcpy(&vb, b + j, sizeof vb);
                const HVX_VectorPair ea_pair = Q6_Wuw_vunpack_Vuh(va);
                const HVX_VectorPair eb_pair = Q6_Wuw_vunpack_Vuh(vb);
                const HVX_Vector da0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(ea_pair), off_a);
                const HVX_Vector db0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(eb_pair), off_b);
                const HVX_Vector pa0 = Q6_Vw_vmpyie_VwVuh(da0, mult_a);
                const HVX_Vector pb0 = Q6_Vw_vmpyie_VwVuh(db0, mult_b);
                const HVX_Vector h0 = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(pa0, 2), Q6_Vw_vasr_VwR(pb0, 2));
                const HVX_Vector r0 = Q6_Vw_vasr_VwR(
                    Q6_Vw_vadd_VwVw(Q6_V_vand_VV(pa0, mask3), Q6_V_vand_VV(pb0, mask3)), 2);
                const HVX_Vector q0 = Q6_Vw_vasr_VwR(
                    Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(h0, r0), round_bias), rshift);
                const HVX_Vector c0 = Q6_Vw_vmin_VwVw(max_code, Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(q0, off_out)));

                const HVX_Vector da1 = Q6_Vw_vadd_VwVw(Q6_V_hi_W(ea_pair), off_a);
                const HVX_Vector db1 = Q6_Vw_vadd_VwVw(Q6_V_hi_W(eb_pair), off_b);
                const HVX_Vector pa1 = Q6_Vw_vmpyie_VwVuh(da1, mult_a);
                const HVX_Vector pb1 = Q6_Vw_vmpyie_VwVuh(db1, mult_b);
                const HVX_Vector h1 = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(pa1, 2), Q6_Vw_vasr_VwR(pb1, 2));
                const HVX_Vector r1 = Q6_Vw_vasr_VwR(
                    Q6_Vw_vadd_VwVw(Q6_V_vand_VV(pa1, mask3), Q6_V_vand_VV(pb1, mask3)), 2);
                const HVX_Vector q1 = Q6_Vw_vasr_VwR(
                    Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(h1, r1), round_bias), rshift);
                const HVX_Vector c1 = Q6_Vw_vmin_VwVw(max_code, Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(q1, off_out)));

                const HVX_Vector packed = Q6_Vuh_vpack_VwVw_sat(c1, c0);
                memcpy(yp + j, &packed, sizeof packed);
            }
            for (; j < chunk; ++j) {
                const int64_t sum = (int64_t)(ap[j] + ea.offset) * ia + (int64_t)(b[j] + eb.offset) * ib;
                const int64_t code = (sum + ((int64_t)1 << (shift - 1))) >> shift;
                yp[j] = clamp16(code - out.offset);
            }
        }
        return;
    }
#endif
    for (size_t i = 0; i < n; ++i) {
        const int64_t sum = (int64_t)(a[i] + ea.offset) * ia + (int64_t)(b[i % period] + eb.offset) * ib;
        const int64_t code = shift > 0 ? (sum + ((int64_t)1 << (shift - 1))) >> shift : sum * ((int64_t)1 << -shift);
        y[i] = clamp16(code - out.offset);
    }
}

void fixed_narrow(const uint16_t *x, size_t n, struct fixed_encoding in, struct fixed_encoding out, uint8_t *y) {
    const int32_t c = in.offset - 256 * out.offset;
#if defined(FIXED_MUTATION) && FIXED_MUTATION == 2
    const int32_t bias = 128;
#else
    const int32_t bias = 128 + (c & 1);
#endif
    for (size_t i = 0; i < n; ++i) {
        const int32_t code = (x[i] + c + bias) >> 8;
        y[i] = (uint8_t)(code < 0 ? 0 : code > 255 ? 255 : code);
    }
}

int fixed_rmsnorm(const uint16_t *x, struct fixed_encoding in, const double *gamma, const double *bias, size_t n,
                  double epsilon, struct fixed_encoding out, uint16_t *y) {
    if (!x || !gamma || !bias || !y || !n || !isfinite(in.scale) || !(in.scale > 0) ||
        !isfinite(out.scale) || !(out.scale > 0) || !isfinite(epsilon) || !(epsilon > 0)) return -1;
    for (size_t i = 0; i < n; ++i)
        if (!isfinite(gamma[i]) || !isfinite(bias[i])) return -1;
#if defined(FIXED_RMSNORM_MUTATION) && FIXED_RMSNORM_MUTATION == 1
    float sum = 0;
    for (size_t i = 0; i < n; ++i) sum += fixed_real(x[i], in) * fixed_real(x[i], in);
    const float root = sqrtf(sum / (float)n + (float)epsilon);
    for (size_t i = 0; i < n; ++i) {
        const float value = fixed_real(x[i], in) / root * (float)gamma[i] + (float)bias[i];
        const float code = floorf(value / (float)out.scale - (float)out.offset);
        y[i] = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
    }
#else
    double sum = 0;
    for (size_t i = 0; i < n; ++i) {
        const double value = ((double)x[i] + in.offset) * in.scale;
        sum += value * value;
    }
    const double root = sqrt(sum / (double)n + epsilon);
    if (!isfinite(root) || !(root > 0)) return -1;
    for (size_t i = 0; i < n; ++i) {
        const double input = ((double)x[i] + in.offset) * in.scale;
        const double value = input / root * gamma[i] + bias[i];
        const double code = floor(value / out.scale - out.offset);  // Toward minus infinity.
        y[i] = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
    }
#endif
    return 0;
}

void fixed_mul(const uint16_t *a, struct fixed_encoding ea, const float *b, size_t period, size_t n,
               struct fixed_encoding out, uint16_t *y) {
    for (size_t i = 0; i < n; ++i) y[i] = (uint16_t)fixed_quantize(fixed_real(a[i], ea) * b[i % period], out, 65535);
}

void fixed_mul_codes(const uint16_t *a, struct fixed_encoding ea, const uint16_t *b, struct fixed_encoding eb,
                     size_t period, size_t n, struct fixed_encoding out, uint16_t *y) {
    for (size_t i = 0; i < n; ++i) {
#ifdef FIXED_MUL_CODES_MUTATION
        y[i] = (uint16_t)fixed_quantize(fixed_real(a[i], ea) * fixed_real(b[i % period], eb), out, 65535);
#else
        const double left = ((int64_t)a[i] + ea.offset) * ea.scale;
        const double right = ((int64_t)b[i % period] + eb.offset) * eb.scale;
        const double code = floor(left * right / out.scale - out.offset + 0.5);
        y[i] = clamp16((int64_t)code);
#endif
    }
}

#ifdef DECODER_BLOCK_FIXED_ROPE_MUL_CACHE
void fixed_mul_codes_head_reuse(const uint16_t *a, struct fixed_encoding ea, const uint16_t *b,
                                struct fixed_encoding eb, size_t n, struct fixed_encoding out, uint16_t *y) {
    double right[DECODER_BLOCK_HEAD];
    for (size_t j = 0; j < DECODER_BLOCK_HEAD; ++j)
        right[j] = ((int64_t)b[j] + eb.offset) * eb.scale;
    for (size_t base = 0; base < n;) {
        const size_t count = n - base < DECODER_BLOCK_HEAD ? n - base : DECODER_BLOCK_HEAD;
        for (size_t j = 0; j < count; ++j) {
            const double left = ((int64_t)a[base + j] + ea.offset) * ea.scale;
            const double code = floor(left * right[j] / out.scale - out.offset + 0.5);
            y[base + j] = clamp16((int64_t)code);
        }
        base += count;
    }
}
#endif

void fixed_softmax(const uint16_t *x, size_t n, struct fixed_encoding in, struct fixed_encoding out, float *scratch,
                   uint16_t *y) {
    uint16_t top = 0;
    for (size_t i = 0; i < n; ++i) top = x[i] > top ? x[i] : top;
    float sum = 0;
    for (size_t i = 0; i < n; ++i) {
        // exp is truncated to 15 fraction bits, so the tail drops out of the sum.
        scratch[i] = floorf(expf((float)((int32_t)x[i] - top) * (float)in.scale) * 32768.0f);
        sum += scratch[i];
    }
    for (size_t i = 0; i < n; ++i) {
        const float code = floorf(scratch[i] / sum / (float)out.scale) - (float)out.offset;
        y[i] = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
    }
}

#ifdef DECODER_BLOCK_FIXED_SOFTMAX_LUT
int fixed_decode_softmax_exp_table(float scale, uint16_t *table) {
    if (!table || !isfinite(scale) || scale < 0.0f) return -1;
    for (uint32_t delta = 0; delta <= UINT16_MAX; ++delta)
        table[delta] = (uint16_t)floorf(expf(-((float)delta) * scale) * 32768.0f);
    return 0;
}

#if defined(__HVX__) && defined(DECODER_BLOCK_FIXED_SOFTMAX_LUT_MAX_HVX)
static uint16_t softmax_lut_max(const uint16_t *x, size_t n) {
    const size_t lanes = sizeof(HVX_Vector) / sizeof(*x);
    if (((uintptr_t)x & (sizeof(HVX_Vector) - 1u)) != 0) {
        uint16_t top = 0;
        for (size_t i = 0; i < n; ++i) top = x[i] > top ? x[i] : top;
        return top;
    }

    size_t i = 0;
    HVX_Vector maximum = Q6_V_vzero();
    for (; n - i >= lanes; i += lanes)
        maximum = Q6_Vuh_vmax_VuhVuh(maximum, *(const HVX_Vector *)(x + i));
    maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 64));
    maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 32));
    maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 16));
    maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 8));
    maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 4));
    maximum = Q6_Vuh_vmax_VuhVuh(maximum, Q6_V_vror_VR(maximum, 2));
    uint16_t top = (uint16_t)Q6_R_vextract_VR(maximum, 0);
    for (; i < n; ++i) top = x[i] > top ? x[i] : top;
    return top;
}
#endif

void fixed_softmax_lut(const uint16_t *x, size_t n, struct fixed_encoding out, const uint16_t *exp_table,
                       float *scratch, uint16_t *y) {
    uint16_t top = 0;
#if defined(__HVX__) && defined(DECODER_BLOCK_FIXED_SOFTMAX_LUT_MAX_HVX)
    top = softmax_lut_max(x, n);
#else
    for (size_t i = 0; i < n; ++i) top = x[i] > top ? x[i] : top;
#endif
    float sum = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t delta = (uint16_t)(top - x[i]);
        scratch[i] = (float)exp_table[delta];
        sum += scratch[i];
    }
#ifdef DECODER_BLOCK_FIXED_SOFTMAX_FAST_CODE
    const float output_scale = (float)out.scale;
    int scale_exponent = 0;
    const float scale_significand = isfinite(output_scale) && output_scale > 0
                                        ? frexpf(output_scale, &scale_exponent)
                                        : 0.0f;
    const int inverse_exponent = 1 - scale_exponent;
    const int power_of_two_scale =
        scale_significand == 0.5f && inverse_exponent >= -126 && inverse_exponent <= 127;
    const float inverse_scale = power_of_two_scale ? ldexpf(1.0f, inverse_exponent) : 0.0f;
#ifdef DECODER_BLOCK_FIXED_SOFTMAX_RECIP_SUM
    const float inverse_sum = power_of_two_scale ? 1.0f / sum : 0.0f;
#endif
#endif
    for (size_t i = 0; i < n; ++i) {
#ifdef DECODER_BLOCK_FIXED_SOFTMAX_FAST_CODE
#ifdef DECODER_BLOCK_FIXED_SOFTMAX_RECIP_SUM
        const float ratio = power_of_two_scale ? scratch[i] * inverse_sum : scratch[i] / sum;
#else
        const float ratio = scratch[i] / sum;
#endif
        const float normalized = power_of_two_scale ? ratio * inverse_scale : ratio / output_scale;
        const float code = normalized >= 0.0f && normalized <= 65535.0f
                               ? (float)(uint32_t)normalized - (float)out.offset
                               : floorf(ratio / output_scale) - (float)out.offset;
#else
        const float code = floorf(scratch[i] / sum / (float)out.scale) - (float)out.offset;
#endif
        y[i] = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
    }
}

#endif

#ifdef DECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT
int fixed_decode_attention_score_table(float multiplier, struct fixed_encoding qk, struct fixed_encoding scaled,
                                       uint16_t mask_code, struct fixed_encoding mask,
                                       struct fixed_encoding masked, int apply_mask, uint16_t *table) {
    if (!table || !isfinite(multiplier) || (apply_mask != 0 && apply_mask != 1) ||
        !isfinite(qk.scale) || !(qk.scale > 0) || !isfinite(scaled.scale) || !(scaled.scale > 0) ||
        (apply_mask && (!isfinite(mask.scale) || !(mask.scale > 0) ||
                        !isfinite(masked.scale) || !(masked.scale > 0)))) return -1;
    for (uint32_t code = 0; code <= UINT16_MAX; ++code) table[code] = (uint16_t)code;
    fixed_mul(table, qk, &multiplier, 1, 65536, scaled, table);
    if (apply_mask) fixed_add(table, scaled, &mask_code, mask, 1, 65536, masked, table);
    return 0;
}
#endif

void fixed_sigmoid(const uint16_t *x, size_t n, struct fixed_encoding in, struct fixed_encoding out, uint16_t *y) {
    for (size_t i = 0; i < n; ++i)
        y[i] = (uint16_t)fixed_quantize(1.0f / (1.0f + expf(-fixed_real(x[i], in))), out, 65535);
}

void fixed_silu_table(struct fixed_encoding gate, struct fixed_encoding sigmoid, struct fixed_encoding silu,
                      uint16_t *table) {
    for (int32_t code = 0; code < 65536; ++code) {
#ifdef FIXED_SILU_TABLE_FP32_MUTATION
        const uint16_t x = (uint16_t)code;
        uint16_t s;
        fixed_sigmoid(&x, 1, gate, sigmoid, &s);
        const float factor = fixed_real(s, sigmoid);
        fixed_mul(&x, gate, &factor, 1, 1, silu, &table[code]);
#else
        const double gate_real = ((int64_t)code + gate.offset) * gate.scale;
        const double sigmoid_real = 1.0 / (1.0 + exp(-gate_real));
        const int64_t sigmoid_code = (int64_t)floor(sigmoid_real / sigmoid.scale - sigmoid.offset + 0.5);
        const uint16_t encoded_sigmoid = clamp16(sigmoid_code);
        const double decoded_sigmoid = ((int64_t)encoded_sigmoid + sigmoid.offset) * sigmoid.scale;
        const int64_t silu_code = (int64_t)floor(gate_real * decoded_sigmoid / silu.scale - silu.offset + 0.5);
        table[code] = clamp16(silu_code);
#endif
    }
}

void fixed_swiglu(const uint16_t *gate, const uint16_t *up, const uint16_t *table, struct fixed_encoding silu,
                  struct fixed_encoding up_in, struct fixed_encoding out, size_t n, uint16_t *y) {
    for (size_t i = 0; i < n; ++i) {
#ifdef FIXED_SWIGLU_FP32_MUTATION
        y[i] = (uint16_t)fixed_quantize(fixed_real(table[gate[i]], silu) * fixed_real(up[i], up_in), out, 65535);
#else
        const double silu_real = ((int64_t)table[gate[i]] + silu.offset) * silu.scale;
        const double up_real = ((int64_t)up[i] + up_in.offset) * up_in.scale;
        const int64_t code = (int64_t)floor(silu_real * up_real / out.scale - out.offset + 0.5);
        y[i] = clamp16(code);
#endif
    }
}
