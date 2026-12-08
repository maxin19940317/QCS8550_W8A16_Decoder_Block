#include "codec.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace qnn_fixed;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
#define CHECK_THROWS(x) do { bool thrown = false; try { x; } catch (const std::exception &) { thrown = true; } CHECK(thrown); } while (0)

static int32_t one(double real, const Encoding &e, Policy policy) {
    int32_t code = -1;
    Counts counts;
    quantize(&real, 1, e, policy, &code, counts);
    return code;
}

int main() {
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    for (const Encoding bad : {Encoding{1, 1, 0, 65535}, Encoding{1, -65536, 0, 65535}, Encoding{1, -256, 0, 255},
                               Encoding{0, 0, 0, 255}, Encoding{-1, 0, 0, 255}, Encoding{nan, 0, 0, 255},
                               Encoding{inf, 0, 0, 255}})
        CHECK_THROWS(validate(bad));

    // A bad input leaves codes and counts untouched.
    const Encoding u16{1, -10, 0, 65535};
    for (const double bad : {nan, inf}) {
        const double input[2] = {1, bad};
        int32_t codes[2] = {7, 7};
        Counts counts;
        CHECK_THROWS(quantize(input, 2, u16, Policy::Fp64CombinedHalfAway, codes, counts));
        CHECK(codes[0] == 7 && codes[1] == 7 && counts.low + counts.high + counts.inside == 0);
    }

    // Negative halves separate the policies: -3.5 + 10 = 6.5.
    CHECK(one(-3.5, u16, Policy::Fp64CombinedHalfAway) == 7);
    CHECK(one(-3.5, u16, Policy::Fp64CombinedHalfEven) == 6);
    CHECK(one(-3.5, u16, Policy::Fp64SplitHalfAway) == 6);
    CHECK(one(-3.5, u16, Policy::Fp32CombinedHalfAway) == 7);
    // Just below a half: FP32 rounds the operand up to the half first.
    CHECK(one(0.499999999, u16, Policy::Fp64CombinedHalfAway) == 10);
    CHECK(one(0.499999999, u16, Policy::Fp32CombinedHalfAway) == 11);
    CHECK_THROWS(parse_policy("half_up"));

    const double wide[4] = {-1e9, 1e9, -10, 65525};
    int32_t codes[4];
    Counts counts;
    quantize(wide, 4, u16, Policy::Fp64CombinedHalfAway, codes, counts);
    CHECK(codes[0] == 0 && codes[1] == 65535 && codes[2] == 0 && codes[3] == 65535);
    CHECK(counts.low == 1 && counts.high == 1 && counts.inside == 2);

    CHECK(one(-200, Encoding{1, 0, -127, 127}, Policy::Fp64CombinedHalfAway) == -127);
    CHECK(one(-7, Encoding{1, 0, INT32_MIN, INT32_MAX}, Policy::Fp64CombinedHalfAway) == -7);

    double real[2];
    const int32_t in[2] = {0, 25};
    dequantize(in, 2, Encoding{0.5, -10, 0, 255}, real);
    CHECK(real[0] == -5.0 && real[1] == 7.5);
    const int32_t outside = 256;
    CHECK_THROWS(dequantize(&outside, 1, Encoding{1, 0, 0, 255}, real));
    std::puts("qnn codec: PASS");
}
