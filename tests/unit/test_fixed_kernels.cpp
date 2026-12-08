// The integer kernels of the C route give the reference codes. The two implementations share no code.
#include "linear.hpp"
extern "C" {
#include "fixed/fixed_kernels.h"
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
    std::puts("fixed kernels: PASS");
}
