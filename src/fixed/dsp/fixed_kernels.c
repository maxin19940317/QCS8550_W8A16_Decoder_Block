// FIXED_MUTATION builds exist only so the tests can show that they detect a missing rule.
#include "fixed_kernels.h"
#include "fixed_profile.h"
#include <math.h>

#ifdef __HVX__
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
    fixed_input_encode_finite(input, count, range, out, codes);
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
