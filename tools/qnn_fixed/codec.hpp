// Fixed affine encodings of the QNN reference: real = scale * (code + offset).
// No rounding policy is a default: the evidence to pick one does not exist yet.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace qnn_fixed {

// Fp64CombinedFloor is not a run policy: it is the adjudicated RmsNorm output rule and cannot be named.
enum class Policy { Fp64CombinedHalfAway, Fp64CombinedHalfEven, Fp64SplitHalfAway, Fp32CombinedHalfAway,
                    Fp64CombinedFloor };

inline Policy parse_policy(const std::string &name) {
    if (name == "fp64_combined_half_away") return Policy::Fp64CombinedHalfAway;
    if (name == "fp64_combined_half_even") return Policy::Fp64CombinedHalfEven;
    if (name == "fp64_split_half_away") return Policy::Fp64SplitHalfAway;
    if (name == "fp32_combined_half_away") return Policy::Fp32CombinedHalfAway;
    throw std::runtime_error("unknown rounding policy: " + name);
}

struct Encoding {
    double scale;
    int32_t offset;
    int32_t qmin;
    int32_t qmax;
};

struct Counts {
    uint64_t low = 0, high = 0, inside = 0;
};

inline void validate(const Encoding &e) {
    if (!std::isfinite(e.scale) || !(e.scale > 0) || e.qmin >= e.qmax)
        throw std::runtime_error("invalid encoding scale or range");
    if (e.qmin == 0 && (e.offset > 0 || e.offset < -static_cast<int64_t>(e.qmax)))
        throw std::runtime_error("invalid encoding offset");
}

inline double rounded(double real, const Encoding &e, Policy policy) {
    switch (policy) {
    case Policy::Fp64CombinedHalfAway:
        return std::round(real / e.scale - e.offset);
    case Policy::Fp64CombinedHalfEven:
        return std::nearbyint(real / e.scale - e.offset);  // Default FP environment: ties to even.
    case Policy::Fp64SplitHalfAway:
        return std::round(real / e.scale) - e.offset;
    case Policy::Fp32CombinedHalfAway: {
        const float ratio = static_cast<float>(real) / static_cast<float>(e.scale);
        return std::round(ratio - static_cast<float>(e.offset));
    }
    case Policy::Fp64CombinedFloor:
        return std::floor(real / e.scale - e.offset);
    }
    throw std::runtime_error("unknown rounding policy");
}

// Writes nothing unless the encoding and every input are valid.
inline void quantize(const double *real, size_t n, const Encoding &e, Policy policy, int32_t *codes, Counts &counts) {
    validate(e);
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(real[i])) throw std::runtime_error("non-finite value");
    std::vector<int32_t> staged(n);
    Counts found;
    for (size_t i = 0; i < n; ++i) {
        const double value = rounded(real[i], e, policy);
        if (std::isnan(value)) throw std::runtime_error("non-finite value");
        if (value < e.qmin) {
            staged[i] = e.qmin;
            ++found.low;
        } else if (value > e.qmax) {
            staged[i] = e.qmax;
            ++found.high;
        } else {
            staged[i] = static_cast<int32_t>(value);
            ++found.inside;
        }
    }
    for (size_t i = 0; i < n; ++i) codes[i] = staged[i];
    counts.low += found.low;
    counts.high += found.high;
    counts.inside += found.inside;
}

inline void dequantize(const int32_t *codes, size_t n, const Encoding &e, double *real) {
    validate(e);
    for (size_t i = 0; i < n; ++i)
        if (codes[i] < e.qmin || codes[i] > e.qmax) throw std::runtime_error("code out of range");
    for (size_t i = 0; i < n; ++i) real[i] = e.scale * (static_cast<int64_t>(codes[i]) + e.offset);
}

}  // namespace qnn_fixed
