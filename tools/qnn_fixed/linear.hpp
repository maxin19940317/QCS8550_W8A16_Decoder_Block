// Matrix products, K/V conversion, Softmax, BiasAdd and Add of the QNN graph. MatMul and BiasAdd are two separate quantization steps.
#pragma once
#include "codec.hpp"

#include <algorithm>

namespace qnn_fixed {

struct Weight {
    size_t rows = 0, width = 0;
    std::vector<int8_t> codes;
    std::vector<float> scale;
};

// acc = sum_k w[n][k] * (x[k] + x_offset) in INT64; real = acc * w_scale[n] * x_scale, in that order.
inline std::vector<double> matmul(const Weight &w, const std::vector<int32_t> &x, const Encoding &in) {
    validate(in);
    if (x.size() != w.width || w.codes.size() != w.rows * w.width || w.scale.size() != w.rows)
        throw std::runtime_error("bad MatMul shape");
    std::vector<int32_t> centered(w.width);
    for (size_t k = 0; k < w.width; ++k) centered[k] = x[k] + in.offset;
    std::vector<double> real(w.rows);
    for (size_t n = 0; n < w.rows; ++n) {
        const int8_t *row = w.codes.data() + n * w.width;
        int64_t acc = 0;
        for (size_t k = 0; k < w.width; ++k) acc += static_cast<int64_t>(row[k]) * centered[k];
        real[n] = static_cast<double>(acc) * static_cast<double>(w.scale[n]) * in.scale;
    }
    return real;
}

// One output of an HTP matrix product, before the output offset is subtracted.
inline double htp_code(int64_t product, int64_t weight_sum, int32_t x_offset, double multiplier) {
    const int64_t acc = ((product >> 8) + ((weight_sum * x_offset + 127) >> 8)) * 256;
    const double value = static_cast<double>(acc) * multiplier;
    return std::floor(std::floor(value * 256 + 0.5) / 256 + 0.5);
}

// The projection as the archived QNN codes show it. With u the unsigned input codes:
//   acc = (floor(sum w*u / 256) + round_half_down(sum w*x_offset / 256)) * 256
//   out = round_half_up(round_half_up(acc * w_scale * x_scale / out_scale * 256) / 256) - out_offset
// The final two-stage rounding is a best fit and still misses some near-half values. Returns the real value of
// the unclamped code, so quantizing it to `out` under any policy yields that code.
inline std::vector<double> htp_matmul(const Weight &w, const std::vector<int32_t> &x, const Encoding &in,
                                      const Encoding &out) {
    validate(in);
    validate(out);
    if (x.size() != w.width || w.codes.size() != w.rows * w.width || w.scale.size() != w.rows)
        throw std::runtime_error("bad MatMul shape");
    std::vector<double> real(w.rows);
    for (size_t n = 0; n < w.rows; ++n) {
        const int8_t *row = w.codes.data() + n * w.width;
        int64_t product = 0, sum = 0;
        for (size_t k = 0; k < w.width; ++k) {
            product += static_cast<int64_t>(row[k]) * x[k];
            sum += row[k];
        }
        // Dequantized value of the code `htp_code - out.offset`.
        real[n] = out.scale * htp_code(product, sum, in.offset,
                                       static_cast<double>(w.scale[n]) * in.scale / out.scale);
    }
    return real;
}

// The K/V U16 to U8 conversion as the archived QNN codes show it, for scales that differ by exactly 256:
//   c = in_offset - 256 * out_offset; code = floor((u + c + 128 + (c & 1)) / 256)
// Other scale ratios have no evidence and return the exact real values.
inline std::vector<double> htp_narrow(const std::vector<int32_t> &x, const Encoding &in, const Encoding &out) {
    validate(in);
    validate(out);
    const bool shift = std::fabs(out.scale / in.scale - 256) < 1e-4;
    const int64_t c = static_cast<int64_t>(in.offset) - 256 * static_cast<int64_t>(out.offset);
    std::vector<double> real(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        if (shift)
            real[i] = out.scale * static_cast<double>(((x[i] + c + 128 + (c & 1)) >> 8) + out.offset);
        else
            real[i] = in.scale * (static_cast<int64_t>(x[i]) + in.offset);
    }
    return real;
}

// Softmax of one row as the archived QNN codes mostly show it: each exp is truncated to 15 fraction bits, so
// the tail below 2^-15 drops out of the sum, and each probability is truncated. A few codes still differ.
inline void htp_softmax(const int32_t *x, size_t n, const Encoding &in, const Encoding &out, double *real) {
    validate(in);
    validate(out);
    if (!n) throw std::runtime_error("empty Softmax row");
    const int32_t top = *std::max_element(x, x + n);
    double sum = 0;
    for (size_t j = 0; j < n; ++j) sum += real[j] = std::floor(std::exp((x[j] - top) * in.scale) * 32768);
    for (size_t j = 0; j < n; ++j) real[j] = out.scale * std::floor(real[j] / sum / out.scale);
}

// BiasAdd and Add as the archived QNN codes show them: both multipliers scale / out_scale are rounded to
// 15 bits under the exponent of the larger one, the integer sum is exact and rounds half up. `y` repeats to
// the length of `x`. Returns the real value of the unclamped code, as htp_matmul does.
inline std::vector<double> htp_add(const std::vector<int32_t> &x, const Encoding &a, const std::vector<int32_t> &y,
                                   const Encoding &b, const Encoding &out) {
    validate(a);
    validate(b);
    validate(out);
    if (y.empty() || x.size() % y.size()) throw std::runtime_error("bad Add shape");
    const double ma = a.scale / out.scale, mb = b.scale / out.scale;
    int exponent = 0;
    std::frexp(std::max(ma, mb), &exponent);
    const int64_t ia = std::llround(std::ldexp(ma, 15 - exponent)), ib = std::llround(std::ldexp(mb, 15 - exponent));
    std::vector<double> real(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const int64_t sum = (static_cast<int64_t>(x[i]) + a.offset) * ia +
                            (static_cast<int64_t>(y[i % y.size()]) + b.offset) * ib;
        real[i] = out.scale * std::floor(std::ldexp(static_cast<double>(sum), exponent - 15) + 0.5);
    }
    return real;
}

}  // namespace qnn_fixed
