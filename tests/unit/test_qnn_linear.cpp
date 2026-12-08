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
    // HTP form: product 1000 keeps 768 (floor to 256); the zero-point term -128 is a tie and goes down to
    // -256. acc is 512, not the exact 872.
    const Weight one{1, 1, {1}, {1.0f}};
    const Encoding shifted{1, -128, 0, 65535};
    CHECK(q(htp_matmul(one, {1000}, shifted, {1, 0, 0, 65535}), {1, 0, 0, 65535}, counts)[0] == 512);
    // Output rounding goes through 8 fraction bits: 100.499 becomes 100.5 and then 101.
    const Encoding fine{512 / 100.499, 0, 0, 65535};
    CHECK(q(htp_matmul(one, {1000}, shifted, fine), fine, counts)[0] == 101);
    const auto codes = q({real[0], real[1], real[2], 1e6, -1e6}, Encoding{1, -3, 0, 100}, counts);
    CHECK(codes[0] == 8 && codes[1] == 0 && codes[2] == 3 && codes[3] == 100 && codes[4] == 0);
    CHECK(counts.low == 2 && counts.high == 1);

    // Add: both multipliers keep 15 bits under the larger one's exponent. 0.75 becomes 24576 / 32768 and
    // 10.49 / 32768 becomes 10 / 32768, so code 65535 gives 20, not the exact 20.98 -> 21.
    const Encoding grid{1, 0, 0, 65535}, large{0.75, 0, 0, 65535}, small{10.49 / 32768, 0, 0, 65535};
    CHECK(q(htp_add({0}, large, {65535}, small, grid), grid, counts)[0] == 20);
    // y repeats over x, offsets are applied before scaling and a half rounds up.
    const Encoding half{0.5, -2, 0, 65535};
    const auto sums = q(htp_add({3, 5}, half, {2}, half, grid), grid, counts);
    CHECK(sums[0] == 1 && sums[1] == 2);
    // K/V conversion: a 127/256 remainder rounds up only when the combined offset is odd.
    const Encoding narrow{256, 0, 0, 255};
    CHECK(q(htp_narrow({382}, {1, -255, 0, 65535}, narrow), narrow, counts)[0] == 1);
    CHECK(q(htp_narrow({383}, {1, -256, 0, 65535}, narrow), narrow, counts)[0] == 0);
    // Softmax: exp(-11) is below 2^-15 and drops out, so the first row takes everything.
    const Encoding probability{1.0 / 65536, 0, 0, 65535};
    const int32_t scores[] = {11, 0};
    double weights[2];
    htp_softmax(scores, 2, {1, 0, 0, 65535}, probability, weights);
    CHECK(weights[0] == 1.0 && weights[1] == 0.0);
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
