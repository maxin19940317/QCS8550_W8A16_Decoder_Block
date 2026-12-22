#include "fixed_kernels.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

enum { LUT_SIZE = 65536, MAX_N = 4096 };
static uint16_t exp_table[LUT_SIZE], input[MAX_N], expected[MAX_N], actual[MAX_N], alias[MAX_N];
static float expected_scratch[MAX_N], actual_scratch[MAX_N];
static uint32_t seed = 0x6a09e667u;

static uint16_t next_code(void) {
    seed = seed * 1664525u + 1013904223u;
    return (uint16_t)(seed >> 16);
}

int main(void) {
    static const float scales[] = {0.00001f, 0.0007f, 0.002315133f, 0.1f, 100.0f};
    static const size_t lengths[] = {1, 2, 63, 64, 65, 511, MAX_N};
    static const struct fixed_encoding outputs[] = {
        {1.0 / 32768.0, 0}, {0.0001, -32}, {0.5, 127},
    };
    for (size_t s = 0; s < sizeof scales / sizeof *scales; ++s) {
        CHECK(fixed_decode_softmax_exp_table(scales[s], exp_table) == 0);
        for (uint32_t delta = 0; delta <= UINT16_MAX; ++delta) {
            const uint16_t reference =
                (uint16_t)floorf(expf(-((float)delta) * scales[s]) * 32768.0f);
            CHECK(exp_table[delta] == reference);
        }
        for (size_t n = 0; n < sizeof lengths / sizeof *lengths; ++n) {
            const size_t count = lengths[n];
            for (int pattern = 0; pattern < 3; ++pattern) {
                for (size_t i = 0; i < count; ++i) {
                    if (pattern == 0) input[i] = next_code();
                    else if (pattern == 1) input[i] = i == count / 2 ? UINT16_MAX : 0;
                    else input[i] = (uint16_t)(32768 + (int)(i % 7) - 3);
                }
                const struct fixed_encoding in = {scales[s], -32768};
                for (size_t o = 0; o < sizeof outputs / sizeof *outputs; ++o) {
                    fixed_softmax(input, count, in, outputs[o], expected_scratch, expected);
                    fixed_softmax_lut(input, count, outputs[o], exp_table, actual_scratch, actual);
                    CHECK(!memcmp(expected_scratch, actual_scratch, count * sizeof(*actual_scratch)));
                    CHECK(!memcmp(expected, actual, count * sizeof(*actual)));
                    memcpy(alias, input, count * sizeof(*input));
                    fixed_softmax_lut(alias, count, outputs[o], exp_table, actual_scratch, alias);
                    CHECK(!memcmp(expected, alias, count * sizeof(*alias)));
                }
            }
        }
    }
    CHECK(fixed_decode_softmax_exp_table(-1.0f, exp_table) != 0);
    CHECK(fixed_decode_softmax_exp_table(NAN, exp_table) != 0);
    CHECK(fixed_decode_softmax_exp_table(INFINITY, exp_table) != 0);
    CHECK(fixed_decode_softmax_exp_table(1.0f, NULL) != 0);
    puts("fixed decode softmax LUT: PASS");
    return 0;
}
