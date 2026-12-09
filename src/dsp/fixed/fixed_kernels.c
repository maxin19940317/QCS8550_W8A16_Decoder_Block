// FIXED_MUTATION builds exist only so the tests can show that they detect a missing rule.
#include "fixed_kernels.h"
#include "fixed_profile.h"
#include <math.h>

#ifdef DECODER_BLOCK_PROFILE
uint64_t fixed_ticks[FIXED_SEGMENT_COUNT], fixed_mark;
#endif

static uint16_t clamp16(int64_t code) {
    return (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
}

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

#ifdef DECODER_BLOCK_PROFILE
// Same result as below, with the integer sums and the FP64 output scaling timed apart in blocks of rows.
void fixed_matmul(const int8_t *codes, const float *scales, size_t rows, size_t width, const uint16_t *x,
                  struct fixed_encoding in, struct fixed_encoding out, uint16_t *y) {
    enum { BLOCK = 64 };
    int64_t product[BLOCK], sum[BLOCK];
    FIXED_LAP(MIDDLE);
    for (size_t first = 0; first < rows; first += BLOCK) {
        const size_t count = rows - first < BLOCK ? rows - first : BLOCK;
        for (size_t n = 0; n < count; ++n) {
            const int8_t *row = codes + (first + n) * width;
            product[n] = sum[n] = 0;
            for (size_t k = 0; k < width; ++k) {
                product[n] += (int32_t)row[k] * (int32_t)x[k];
                sum[n] += row[k];
            }
        }
        FIXED_LAP(PROJECT_SUM);
        for (size_t n = 0; n < count; ++n)
            y[first + n] = fixed_product_code(product[n], sum[n], in.offset,
                                              (double)scales[first + n] * in.scale / out.scale, out);
        FIXED_LAP(PROJECT_SCALE);
    }
}
#else
void fixed_matmul(const int8_t *codes, const float *scales, size_t rows, size_t width, const uint16_t *x,
                  struct fixed_encoding in, struct fixed_encoding out, uint16_t *y) {
    for (size_t n = 0; n < rows; ++n) {
        const int8_t *row = codes + n * width;
        int64_t product = 0, sum = 0;
        for (size_t k = 0; k < width; ++k) {
            product += (int32_t)row[k] * (int32_t)x[k];
            sum += row[k];
        }
        y[n] = fixed_product_code(product, sum, in.offset, (double)scales[n] * in.scale / out.scale, out);
    }
}
#endif

void fixed_add(const uint16_t *a, struct fixed_encoding ea, const uint16_t *b, struct fixed_encoding eb, size_t period,
               size_t n, struct fixed_encoding out, uint16_t *y) {
    const double ma = ea.scale / out.scale, mb = eb.scale / out.scale;
    int exponent = 0;
    frexp(ma > mb ? ma : mb, &exponent);
    const int shift = 15 - exponent;  // Both multipliers keep 15 bits under the larger exponent.
    const int64_t ia = llround(ldexp(ma, shift)), ib = llround(ldexp(mb, shift));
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

void fixed_rmsnorm(const uint16_t *x, struct fixed_encoding in, const float *gamma, const float *bias, size_t n,
                   float epsilon, struct fixed_encoding out, uint16_t *y) {
    float sum = 0;
    for (size_t i = 0; i < n; ++i) sum += fixed_real(x[i], in) * fixed_real(x[i], in);
    const float root = sqrtf(sum / (float)n + epsilon);
    for (size_t i = 0; i < n; ++i) {
        const float value = fixed_real(x[i], in) / root * gamma[i] + bias[i];
        const float code = floorf(value / (float)out.scale - (float)out.offset);  // Toward minus infinity.
        y[i] = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
    }
}

void fixed_mul(const uint16_t *a, struct fixed_encoding ea, const float *b, size_t period, size_t n,
               struct fixed_encoding out, uint16_t *y) {
    for (size_t i = 0; i < n; ++i) y[i] = (uint16_t)fixed_quantize(fixed_real(a[i], ea) * b[i % period], out, 65535);
}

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

void fixed_sigmoid(const uint16_t *x, size_t n, struct fixed_encoding in, struct fixed_encoding out, uint16_t *y) {
    for (size_t i = 0; i < n; ++i)
        y[i] = (uint16_t)fixed_quantize(1.0f / (1.0f + expf(-fixed_real(x[i], in))), out, 65535);
}
