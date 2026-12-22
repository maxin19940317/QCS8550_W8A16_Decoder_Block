#include "fixed_kernels.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { MAX_N = 4096, LUT_SIZE = 65536 };

static uint16_t exp_table[LUT_SIZE], input[MAX_N] __attribute__((aligned(128)));
static uint16_t expected[MAX_N], actual[MAX_N];
static float expected_scratch[MAX_N], actual_scratch[MAX_N];
static uint32_t seed = 0x6a09e667u;

static uint16_t next_code(void) {
    seed = seed * 1664525u + 1013904223u;
    return (uint16_t)(seed >> 16);
}

static int check(size_t n, int pattern, struct fixed_encoding out) {
    for (size_t i = 0; i < n; ++i) {
        if (pattern == 0) input[i] = next_code();
        else if (pattern == 1) input[i] = 0;
        else if (pattern == 2) input[i] = UINT16_MAX;
        else input[i] = (uint16_t)(i * 997u + 31u);
    }
    if (pattern == 1) input[n / 2] = UINT16_MAX;
    if (pattern == 2) input[n - 1] = 0;
    if (pattern == 3) input[n - 1] = UINT16_MAX;

    uint16_t top = 0;
    for (size_t i = 0; i < n; ++i) top = input[i] > top ? input[i] : top;
    float sum = 0;
    for (size_t i = 0; i < n; ++i) {
        expected_scratch[i] = (float)exp_table[(uint16_t)(top - input[i])];
        sum += expected_scratch[i];
    }
    for (size_t i = 0; i < n; ++i) {
        const float code = floorf(expected_scratch[i] / sum / (float)out.scale) - (float)out.offset;
        expected[i] = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
    }
    fixed_softmax_lut(input, n, out, exp_table, actual_scratch, actual);
    return !memcmp(expected_scratch, actual_scratch, n * sizeof(*actual_scratch)) &&
           !memcmp(expected, actual, n * sizeof(*actual));
}

int main(void) {
    static const size_t lengths[] = {1, 2, 63, 64, 65, 127, 128, 129, MAX_N};
    static const struct fixed_encoding outputs[] = {{1.0 / 32768.0, 0}, {0.0001, -32}, {0.5, 127}};
    if (((uintptr_t)input & 127u) != 0) return 1;
    for (uint32_t delta = 0; delta <= UINT16_MAX; ++delta)
        exp_table[delta] = (uint16_t)(32768u / (delta + 1u));
    for (size_t n = 0; n < sizeof lengths / sizeof *lengths; ++n)
        for (int pattern = 0; pattern < 4; ++pattern)
            for (size_t o = 0; o < sizeof outputs / sizeof *outputs; ++o)
                if (!check(lengths[n], pattern, outputs[o])) {
                    fprintf(stderr, "softmax max mismatch: n=%zu pattern=%d output=%zu\n",
                            lengths[n], pattern, o);
                    return 1;
                }
    puts("fixed softmax max HVX: PASS");
    return 0;
}
