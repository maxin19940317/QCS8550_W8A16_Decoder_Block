#include "guarded.h"

#include <stdio.h>
#include <stdlib.h>

enum { WIDTH = 896, ROWS = 512 };
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static uint32_t random_state = 8550;
static uint32_t next_random(void) {
    random_state ^= random_state << 13;
    random_state ^= random_state >> 17;
    random_state ^= random_state << 5;
    return random_state;
}

int main(int argc, char **argv) {
    CHECK(argc == 1 || argc == 2);
    FILE *report = argc == 2 ? fopen(argv[1], "w") : stdout;
    CHECK(report);
    const struct fixed_encoding in = {0.026809655129909515, -3848};
    const struct fixed_encoding out = {0.000702570891007781, -26969};
    const double epsilon = 9.999999974752427e-7;
    uint16_t x[WIDTH], expected[WIDTH];
    double gamma[WIDTH], bias[WIDTH];
    size_t fallback_count = 0, fast_count = 0;
    for (size_t row = 0; row < ROWS; ++row) {
        double sum = 0;
        for (size_t i = 0; i < WIDTH; ++i) {
            x[i] = row == 0 ? 68 : (uint16_t)next_random();
            const double value = ((double)x[i] + in.offset) * in.scale;
            sum += value * value;
        }
        const double root = sqrt(sum / WIDTH + epsilon);
        for (size_t i = 0; i < WIDTH; ++i) {
            const double value = ((double)x[i] + in.offset) * in.scale;
            bias[i] = 0;
            if (row == 0) gamma[i] = -16.551867622058229;
            else if (value == 0) gamma[i] = 1;
            else {
                const double target = (double)(next_random() % 60000 + 1000);
                gamma[i] = (target + out.offset) * out.scale / (value / root);
                if (i % 3 == 1) gamma[i] = nextafter(gamma[i], INFINITY);
                if (i % 3 == 2) gamma[i] = nextafter(gamma[i], -INFINITY);
                if (i % 4 == 0) gamma[i] *= 1.00001;
                if (!rms_guard_range(gamma[i])) gamma[i] = 1;
            }
        }
        CHECK(rms_guard_parameters(in, out, gamma, bias, WIDTH));
        CHECK(!fixed_rmsnorm(x, in, gamma, bias, WIDTH, epsilon, out, expected));
        const double inv_root = 1.0 / root, inv_scale = 1.0 / out.scale;
        for (size_t i = 0; i < WIDTH; ++i) {
            int fallback;
            const uint16_t actual = rms_guarded_code(x[i], in, out, root, inv_root,
                                                     inv_scale, gamma[i], bias[i], &fallback);
            CHECK(actual == expected[i]);
            if (row == 0) CHECK(fallback && actual == 50528);
            fallback_count += (size_t)fallback;
            fast_count += (size_t)!fallback;
        }
    }
    gamma[0] = NAN;
    CHECK(!rms_guard_parameters(in, out, gamma, bias, WIDTH));
    gamma[0] = 1;
    bias[0] = INFINITY;
    CHECK(!rms_guard_parameters(in, out, gamma, bias, WIDTH));
    bias[0] = 0;
    struct fixed_encoding invalid = out;
    invalid.scale = 0;
    CHECK(!rms_guard_parameters(in, invalid, gamma, bias, WIDTH));
    CHECK(fallback_count && fast_count);
    CHECK(fprintf(report, "RMS_GUARDED_BOUNDARY status=0 codes=%u fallback=%zu fast=%zu\n",
                  (unsigned)(WIDTH * ROWS), fallback_count, fast_count) > 0);
    return report == stdout ? 0 : fclose(report);
}
