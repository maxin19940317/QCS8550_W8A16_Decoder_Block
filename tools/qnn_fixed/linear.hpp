// Weight MatMul and BiasAdd of the QNN graph: two separate quantization steps.
#pragma once
#include "codec.hpp"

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

// The already quantized MatMul output is dequantized, added to the dequantized bias, and quantized again
// by the caller to the output encoding.
inline std::vector<double> bias_add(const std::vector<int32_t> &x, const Encoding &in,
                                    const std::vector<double> &bias) {
    if (x.size() != bias.size()) throw std::runtime_error("bad BiasAdd shape");
    std::vector<double> real(x.size());
    dequantize(x.data(), x.size(), in, real.data());
    for (size_t i = 0; i < real.size(); ++i) real[i] += bias[i];
    return real;
}

}  // namespace qnn_fixed
