// The integer kernels of the C route give the reference codes. The two implementations share no code.
#include "linear.hpp"
extern "C" {
#include "fixed_kernels.h"
}

#include <cstdio>
#include <cstdlib>
#include <random>

using namespace qnn_fixed;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

static std::vector<int32_t> codes_of(const std::vector<double> &real, const Encoding &e) {
    std::vector<int32_t> codes(real.size());
    Counts counts;
    quantize(real.data(), real.size(), e, Policy::Fp64CombinedHalfAway, codes.data(), counts);
    return codes;
}

static fixed_encoding c_of(const Encoding &e) {
    return {e.scale, e.offset};
}

static bool same(const std::vector<uint16_t> &mine, const std::vector<int32_t> &theirs) {
    return mine.size() == theirs.size() && std::equal(mine.begin(), mine.end(), theirs.begin());
}

int main() {
    std::mt19937 rng(7);
    auto pick = [&](int low, int high) { return std::uniform_int_distribution<int>(low, high)(rng); };
    auto scale = [&](double low, double high) { return std::uniform_real_distribution<double>(low, high)(rng); };
    auto random_codes = [&](size_t n) {
        std::vector<int32_t> x(n);
        for (auto &v : x) v = pick(0, 65535);
        return x;
    };

    for (int round = 0; round < 40; ++round) {
        const size_t rows = 16, width = 896, n = 512;
        const Encoding in{scale(5e-5, 3e-4), -pick(20000, 45000), 0, 65535};
        const Encoding out{scale(3e-4, 3e-3), -pick(20000, 45000), 0, 65535};

        Weight w{rows, width, std::vector<int8_t>(rows * width), std::vector<float>(rows)};
        for (auto &c : w.codes) c = static_cast<int8_t>(pick(-127, 127));
        for (auto &s : w.scale) s = static_cast<float>(scale(1e-3, 1e-2));
        const auto x = random_codes(width);
        const std::vector<uint16_t> ux(x.begin(), x.end());
        std::vector<uint16_t> y(rows);
        fixed_matmul(w.codes.data(), w.scale.data(), rows, width, ux.data(), c_of(in), c_of(out), y.data());
        CHECK(same(y, codes_of(htp_matmul(w, x, in, out), out)));

        const Encoding other{scale(1e-6, 1e-2), -pick(0, 65535), 0, 65535};
        const auto a = random_codes(n), b = random_codes(n / 4);
        const std::vector<uint16_t> ua(a.begin(), a.end()), ub(b.begin(), b.end());
        std::vector<uint16_t> sum(n);
        fixed_add(ua.data(), c_of(in), ub.data(), c_of(other), n / 4, n, c_of(out), sum.data());
        CHECK(same(sum, codes_of(htp_add(a, in, b, other, out), out)));
    }

    // Every U16 code, with an odd and an even combined offset.
    std::vector<int32_t> all(65536);
    std::vector<uint16_t> uall(65536);
    for (int i = 0; i < 65536; ++i) uall[i] = all[i] = i;
    for (const int offset : {-29707, -31332, -30388, -34393}) {
        const Encoding in{4e-4, offset, 0, 65535}, out{256 * 4e-4, -120, 0, 255};
        std::vector<uint8_t> narrow(all.size());
        fixed_narrow(uall.data(), all.size(), c_of(in), c_of(out), narrow.data());
        const auto expected = codes_of(htp_narrow(all, in, out), out);
        CHECK(std::equal(narrow.begin(), narrow.end(), expected.begin()));
    }
    // The SiLU table path gives the codes of the sigmoid and product nodes it replaces.
    {
        const fixed_encoding gate{3e-4, -30000}, sigmoid{1.0 / 65536, 0}, silu{2e-4, -2000}, up{4e-4, -33000},
            product{5e-4, -32000};
        std::vector<uint16_t> g(65536), u(65536), expected_table(65536), expected(65536), table(65536), mine(65536);
        auto encode = [](double real, fixed_encoding e) {
            const double code = std::floor(real / e.scale - e.offset + 0.5);
            return static_cast<uint16_t>(code < 0 ? 0 : code > 65535 ? 65535 : code);
        };
        for (int i = 0; i < 65536; ++i) {
            g[i] = static_cast<uint16_t>(i);
            u[i] = static_cast<uint16_t>(pick(0, 65535));
            const double gate_real = (static_cast<int64_t>(g[i]) + gate.offset) * gate.scale;
            const uint16_t sigmoid_code = encode(1.0 / (1.0 + std::exp(-gate_real)), sigmoid);
            const double sigmoid_real = (static_cast<int64_t>(sigmoid_code) + sigmoid.offset) * sigmoid.scale;
            expected_table[i] = encode(gate_real * sigmoid_real, silu);
            const double silu_real = (static_cast<int64_t>(expected_table[i]) + silu.offset) * silu.scale;
            const double up_real = (static_cast<int64_t>(u[i]) + up.offset) * up.scale;
            expected[i] = encode(silu_real * up_real, product);
        }
        fixed_silu_table(gate, sigmoid, silu, table.data());
        fixed_swiglu(g.data(), u.data(), table.data(), silu, up, product, g.size(), mine.data());
        CHECK(table == expected_table && mine == expected);
    }
    std::puts("fixed kernels: PASS");
}
