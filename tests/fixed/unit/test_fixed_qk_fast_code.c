#include "fixed_kernels.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static uint32_t seed = 0x243f6a88u;

static uint32_t next_u32(void) {
    seed = seed * 1664525u + 1013904223u;
    return seed;
}

static int check_case(int64_t product, int64_t weight_sum, int32_t input_offset, double multiplier,
                      struct fixed_encoding out) {
    const uint16_t expected = fixed_product_code(product, weight_sum, input_offset, multiplier, out);
    const uint16_t actual = fixed_product_code_fast(product, weight_sum, input_offset, multiplier, out);
    CHECK(actual == expected);
    return 0;
}

int main(void) {
    static const double multipliers[] = {0.0, 1e-12, 0.00001, 0.0007, 0.125, 1.0, -0.003, 1e20};
    static const int32_t offsets[] = {-32768, -1, 0, 4096, INT32_MIN, INT32_MAX};
    for (size_t m = 0; m < sizeof multipliers / sizeof *multipliers; ++m)
        for (size_t o = 0; o < sizeof offsets / sizeof *offsets; ++o)
            for (int i = -256; i <= 256; ++i) {
                const int64_t product = (int64_t)i * 65537;
                const int64_t weight_sum = (int64_t)i * 31;
                CHECK(check_case(product, weight_sum, -32768, multipliers[m],
                                 (struct fixed_encoding){0.0007, offsets[o]}) == 0);
            }

    CHECK(check_case(INT64_MAX, 0, 0, 1.0, (struct fixed_encoding){1.0, 0}) == 0);
    CHECK(check_case(INT64_MIN, 0, 0, 1.0, (struct fixed_encoding){1.0, 0}) == 0);
    for (int i = 0; i < 200000; ++i) {
        const int64_t product = (int64_t)(int32_t)next_u32() * 32768;
        const int64_t weight_sum = (int32_t)(next_u32() % 32769) - 8192;
        const int32_t input_offset = (int32_t)(next_u32() % 65536) - 32768;
        const double multiplier = multipliers[next_u32() % (sizeof multipliers / sizeof *multipliers)];
        const int32_t offset = offsets[next_u32() % (sizeof offsets / sizeof *offsets)];
        CHECK(check_case(product, weight_sum, input_offset, multiplier,
                         (struct fixed_encoding){0.001, offset}) == 0);
    }
    puts("fixed QK fast quantization: PASS");
    return 0;
}
