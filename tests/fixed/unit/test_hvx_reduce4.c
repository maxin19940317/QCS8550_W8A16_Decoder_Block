#include "linear_hvx.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static int32_t values[4][32] __attribute__((aligned(128)));
static int32_t reduced[32] __attribute__((aligned(128)));

int main(void) {
    uint32_t state = 0x9e3779b9u;
    for (int test = 0; test < 256; ++test) {
        int64_t expected[4] = {0, 0, 0, 0};
        for (int lane = 0; lane < 32; ++lane) {
            for (int row = 0; row < 4; ++row) {
                state = state * 1664525u + 1013904223u;
                values[row][lane] = (int32_t)(state % 200001u) - 100000;
                expected[row] += values[row][lane];
            }
        }
        const HVX_Vector actual = decoder_hvx_reduce4_words(
            *(const HVX_Vector *)values[0], *(const HVX_Vector *)values[1],
            *(const HVX_Vector *)values[2], *(const HVX_Vector *)values[3]);
        *(HVX_Vector *)reduced = actual;
        for (int row = 0; row < 4; ++row) CHECK(reduced[row] == expected[row]);
    }
    puts("HVX reduce4: PASS");
    return 0;
}
