#include "fixed_project.h"
#include "fixed_kernels.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(void) {
    enum { ROWS = 5, WIDTH = 8 };
    const float scales[ROWS] = {0.14285715f, 0.0009765625f, 0.0f, 3.14159f, 1.0e-20f};
    const int8_t weights[ROWS * WIDTH] = {
        3, -7, 11, -13, 17, -19, 23, -29,
        -31, 37, -41, 43, -47, 53, -59, 61,
        0, 0, 0, 0, 0, 0, 0, 0,
        67, -71, 73, -79, 83, -89, 97, -101,
        -103, 107, -109, 113, -1, 2, -3, 5,
    };
    const uint16_t input[WIDTH] = {0, 1, 257, 1024, 16384, 32768, 49152, 65535};
    const double scales_in[] = {0.0001, 0.125, 1.0};
    const double scales_out[] = {0.0003, 0.0625, 1.0};
    const struct fixed_encoding output_encoding = {0.00390625, -32768};

    for (size_t pair = 0; pair < sizeof scales_in / sizeof scales_in[0]; ++pair) {
        const struct fixed_encoding input_encoding = {scales_in[pair], -32768};
        const struct fixed_encoding out = {scales_out[pair], output_encoding.offset};
        double multipliers[ROWS];
        uint16_t direct[ROWS], cached[ROWS];
        fixed_project_build_multiplier_cache(scales, ROWS, input_encoding.scale, out.scale, multipliers);
        for (size_t row = 0; row < ROWS; ++row) {
            const double expected = (double)scales[row] * input_encoding.scale / out.scale;
            CHECK(memcmp(&multipliers[row], &expected, sizeof expected) == 0);
        }
        fixed_matmul(weights, scales, ROWS, WIDTH, input, input_encoding, out, direct);
        fixed_matmul_with_multipliers(weights, scales, multipliers, ROWS, WIDTH, input, input_encoding, out, cached);
        CHECK(memcmp(direct, cached, sizeof direct) == 0);
    }

    puts("fixed projection multiplier cache: PASS");
    return 0;
}
