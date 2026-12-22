#ifndef T512_RMS_GUARDED_PROBE_H
#define T512_RMS_GUARDED_PROBE_H

#include "fixed_kernels.h"
#include <math.h>
#include <stdint.h>

static int rms_guard_range(double value) {
    const double magnitude = fabs(value);
    return value == 0 || (isfinite(value) && magnitude >= 1e-12 && magnitude <= 1e6);
}

static int rms_guard_parameters(struct fixed_encoding in, struct fixed_encoding out,
                                const double *gamma, const double *bias, size_t width) {
    if (!(in.scale >= 1e-12 && in.scale <= 1e6) ||
        !(out.scale >= 1e-12 && out.scale <= 1e6) ||
        in.offset < -65535 || in.offset > 65535) return 0;
    for (size_t i = 0; i < width; ++i)
        if (!rms_guard_range(gamma[i]) || !rms_guard_range(bias[i])) return 0;
    return 1;
}

static uint16_t rms_guarded_code(uint16_t input_code, struct fixed_encoding in,
                                 struct fixed_encoding out, double root, double inv_root,
                                 double inv_scale, double gamma, double bias, int *fallback) {
    const double input = ((double)input_code + in.offset) * in.scale;
    const double product = (input * inv_root) * gamma;
    const double value = product + bias;
    const double estimate = value * inv_scale - out.offset;
    if (root >= 1e-12 && root <= 1e12 && estimate >= 0 && estimate < 65535) {
        const uint32_t lower = (uint32_t)estimate;
        const double fraction = estimate - lower;
        const double error = ((fabs(product) + fabs(bias)) * inv_scale +
                              fabs((double)out.offset) + 1.0) * 0x1p-40;
        if (fraction > error && 1.0 - fraction > error) {
            *fallback = 0;
            return (uint16_t)lower;
        }
    }
    *fallback = 1;
    const double exact_value = input / root * gamma + bias;
    const double code = floor(exact_value / out.scale - out.offset);
    return (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
}

#endif
