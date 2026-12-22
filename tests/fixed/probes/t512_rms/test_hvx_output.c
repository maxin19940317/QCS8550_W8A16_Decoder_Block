#include "fixed_kernels.h"
#include "hvx_output.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { WIDTH = 896, ROWS = 512 };
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static uint32_t state = 8550;
static uint32_t random_value(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

int main(int argc, char **argv) {
    CHECK(argc == 2);
    FILE *report = fopen(argv[1], "w");
    CHECK(report);
    const struct fixed_encoding in = {0.026809655129909515, -3848};
    const struct fixed_encoding out = {0.000702570891007781, -26969};
    const double epsilon = 9.999999974752427e-7;
    uint16_t x[WIDTH], expected[WIDTH], actual[WIDTH];
    double gamma[WIDTH], bias[WIDTH];
    float gamma_f[WIDTH], bias_f[WIDTH];
    size_t fallback = 0, mismatch = 0, low = 0, high = 0, first = (size_t)ROWS * WIDTH;
    for (size_t row = 0; row < ROWS; ++row) {
        double sum = 0;
        for (size_t i = 0; i < WIDTH; ++i) {
            x[i] = (uint16_t)random_value();
            const double value = ((double)x[i] + in.offset) * in.scale;
            sum += value * value;
        }
        const double root = sqrt(sum / WIDTH + epsilon);
        for (size_t i = 0; i < WIDTH; ++i) {
            const double value = ((double)x[i] + in.offset) * in.scale;
            bias[i] = i % 5 == 0 ? 0.25 : 0;
            const double target = (double)(random_value() % 68000) - 1000 +
                                  (i % 3 == 0 ? 0.5 : 0.0);
            gamma[i] = value == 0 ? 1 : ((target + out.offset) * out.scale - bias[i]) / (value / root);
            if (i % 3 == 1) gamma[i] = nextafter(gamma[i], INFINITY);
            if (i % 3 == 2) gamma[i] = nextafter(gamma[i], -INFINITY);
            gamma_f[i] = (float)gamma[i];
            bias_f[i] = (float)(bias[i] / out.scale - out.offset);
        }
        CHECK(!fixed_rmsnorm(x, in, gamma, bias, WIDTH, epsilon, out, expected));
        fallback += rms_hvx_output(x, 1, WIDTH, in, out, gamma, bias, &root,
                                   gamma_f, bias_f, actual);
        for (size_t i = 0; i < WIDTH; ++i) {
            low += (size_t)(expected[i] == 0);
            high += (size_t)(expected[i] == 65535);
            if (expected[i] != actual[i]) {
                if (!mismatch) first = row * WIDTH + i;
                ++mismatch;
            }
        }
    }
    CHECK(fprintf(report, "HVX_RMS_BOUNDARY codes=%u fallback=%zu low=%zu high=%zu mismatch=%zu first=%zu\n",
                  WIDTH * ROWS, fallback, low, high, mismatch, first) > 0);
    CHECK(!fclose(report));
    CHECK(fallback > 0 && fallback < (size_t)WIDTH * ROWS && low > 0 && high > 0 && mismatch == 0);
    return 0;
}
