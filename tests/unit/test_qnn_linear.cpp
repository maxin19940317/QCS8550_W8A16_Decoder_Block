#include "block.hpp"

#include <cstdio>
#include <cstdlib>

using namespace qnn_fixed;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

static std::vector<int32_t> q(const std::vector<double> &real, const Encoding &e, Counts &counts) {
    std::vector<int32_t> codes(real.size());
    quantize(real.data(), real.size(), e, Policy::Fp64CombinedHalfAway, codes.data(), counts);
    return codes;
}

int main() {
    // x codes {12, 7} with offset -10 and scale 0.5: centered {2, -3}.
    const Encoding in{0.5, -10, 0, 65535};
    const Weight w{3, 2, {1, -1, -2, 3, 100, 100}, {2.0f, 1.0f, 0.0f}};
    const auto real = matmul(w, {12, 7}, in);
    // acc {5, -13, -100}; times w_scale then x_scale. The zero-scale row is exactly zero.
    CHECK(real[0] == 5.0 && real[1] == -6.5 && real[2] == 0.0);

    Counts counts;
    const auto codes = q({real[0], real[1], real[2], 1e6, -1e6}, Encoding{1, -3, 0, 100}, counts);
    CHECK(codes[0] == 8 && codes[1] == 0 && codes[2] == 3 && codes[3] == 100 && codes[4] == 0);
    CHECK(counts.low == 2 && counts.high == 1);

    // Two quantizations differ from one: product 0.4 and bias 0.4 on an integer grid.
    const Encoding grid{1, -10, 0, 65535};
    const auto split = q(bias_add(q({0.4}, grid, counts), grid, {0.4}), grid, counts);
    const auto merged = q({0.4 + 0.4}, grid, counts);
    CHECK(split[0] == 10 && merged[0] == 11);
    // A refused rename is retried; other errors and persistent refusals are not swallowed.
    int calls = 0;
    const auto refuse = [&](std::errc code, int times) {
        return [&calls, code, times] {
            if (++calls <= times)
                throw std::filesystem::filesystem_error("rename", std::make_error_code(code));
        };
    };
    const std::chrono::milliseconds none(0);
    publish(refuse(std::errc::permission_denied, 2), 5, none);
    CHECK(calls == 3);
    for (const auto code : {std::errc::permission_denied, std::errc::no_such_file_or_directory}) {
        calls = 0;
        bool thrown = false;
        try {
            publish(refuse(code, 99), 5, none);
        } catch (const std::filesystem::filesystem_error &) {
            thrown = true;
        }
        CHECK(thrown && calls == (code == std::errc::permission_denied ? 5 : 1));
    }
    std::puts("qnn linear: PASS");
}
