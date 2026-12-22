#ifndef T512_RMS_HVX_OUTPUT_H
#define T512_RMS_HVX_OUTPUT_H

#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#ifdef RMS_HVX_AUDIT
struct rms_hvx_audit {
    float *estimate, *fractional;
    int32_t *candidate, *safe;
};
static struct rms_hvx_audit *rms_hvx_audit;
#endif

static int hvx_float_bits(float value) {
    int bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}

static size_t rms_hvx_output(const uint16_t *input, size_t rows, size_t width,
                             struct fixed_encoding in, struct fixed_encoding out,
                             const double *gamma, const double *bias, const double *roots,
                             const float *gamma_f, const float *bias_f, uint16_t *output) {
    size_t fallbacks = 0;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one = Q6_V_vsplat_R(1);
    const HVX_Vector offset = Q6_V_vsplat_R(in.offset);
    const HVX_Vector limit = Q6_V_vsplat_R(hvx_float_bits(65535.0f));
    const HVX_Vector low_margin = Q6_V_vsplat_R(hvx_float_bits(0.125f));
    const HVX_Vector high_margin = Q6_V_vsplat_R(hvx_float_bits(0.875f));
    for (size_t row = 0; row < rows; ++row) {
        const float row_scale = (float)((in.scale / roots[row]) / out.scale);
        const HVX_Vector scale = Q6_V_vsplat_R(hvx_float_bits(row_scale));
        for (size_t col = 0; col < width; col += 64) {
            HVX_Vector packed;
            memcpy(&packed, input + row * width + col, sizeof packed);
            const HVX_VectorPair expanded = Q6_Wuw_vunpack_Vuh(packed);
            const HVX_Vector lanes[2] = {Q6_V_lo_W(expanded), Q6_V_hi_W(expanded)};
            for (size_t part = 0; part < 2; ++part) {
                const size_t base = col + 32 * part;
                HVX_Vector g, b;
                memcpy(&g, gamma_f + base, sizeof g);
                memcpy(&b, bias_f + base, sizeof b);
                const HVX_Vector centered = Q6_Vw_vadd_VwVw(lanes[part], offset);
                const HVX_Vector x = Q6_Vsf_equals_Vw(centered);
                const HVX_Vector scaled = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, scale));
                const HVX_Vector product = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scaled, g));
                const HVX_Vector estimate = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(product, b));
                const HVX_Vector clamped = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(estimate, zero), limit);
                const HVX_Vector integer = Q6_Vw_equals_Vsf(clamped);
                const HVX_Vector fractional = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vsub_VsfVsf(estimate, Q6_Vsf_equals_Vw(integer)));
                HVX_VectorPred safe = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(fractional, low_margin),
                                                  Q6_Q_vcmp_gt_VsfVsf(high_margin, fractional));
                safe = Q6_Q_and_QQ(safe, Q6_Q_vcmp_gt_VsfVsf(estimate, zero));
                safe = Q6_Q_and_QQ(safe, Q6_Q_vcmp_gt_VsfVsf(limit, estimate));
                int32_t codes[32] __attribute__((aligned(128)));
                int32_t flags[32] __attribute__((aligned(128)));
                *(HVX_Vector *)codes = integer;
                *(HVX_Vector *)flags = Q6_V_vmux_QVV(safe, one, zero);
#ifdef RMS_HVX_AUDIT
                float estimates[32] __attribute__((aligned(128)));
                float fractions[32] __attribute__((aligned(128)));
                *(HVX_Vector *)estimates = estimate;
                *(HVX_Vector *)fractions = fractional;
#endif
                for (size_t lane = 0; lane < 32; ++lane) {
                    const size_t i = base + lane;
                    const size_t at = row * width + i;
#ifdef RMS_HVX_AUDIT
                    if (rms_hvx_audit) {
                        rms_hvx_audit->estimate[at] = estimates[lane];
                        rms_hvx_audit->fractional[at] = fractions[lane];
                        rms_hvx_audit->candidate[at] = codes[lane];
                        rms_hvx_audit->safe[at] = flags[lane];
                    }
#endif
                    if (flags[lane]) {
                        output[at] = (uint16_t)codes[lane];
                    } else {
                        const double x_exact = ((double)input[at] + in.offset) * in.scale;
                        const double value = x_exact / roots[row] * gamma[i] + bias[i];
                        const double code = floor(value / out.scale - out.offset);
                        output[at] = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
                        ++fallbacks;
                    }
                }
            }
        }
    }
    return fallbacks;
}

#endif
