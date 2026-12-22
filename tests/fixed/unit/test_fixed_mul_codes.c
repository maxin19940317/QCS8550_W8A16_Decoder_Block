#include "fixed_kernels.h"
#ifdef DECODER_BLOCK_FIXED_ROPE_MUL_CACHE
#include "decoder_block.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); \
        exit(1); \
    } \
} while (0)

#ifdef DECODER_BLOCK_FIXED_ROPE_MUL_CACHE
static void check_head_reuse(struct fixed_encoding ea, struct fixed_encoding eb, struct fixed_encoding out,
                             uint32_t seed, size_t n) {
    enum { CAPACITY = DECODER_BLOCK_HEAD * 14 + 37 };
    uint16_t a[CAPACITY], b[DECODER_BLOCK_HEAD], expected[CAPACITY], actual[CAPACITY];
    for (size_t i = 0; i < CAPACITY; ++i) {
        seed = seed * 1664525u + 1013904223u;
        a[i] = (uint16_t)(seed >> 16);
    }
    for (size_t i = 0; i < DECODER_BLOCK_HEAD; ++i) {
        seed = seed * 1664525u + 1013904223u;
        b[i] = (uint16_t)(seed >> 16);
    }
    fixed_mul_codes(a, ea, b, eb, DECODER_BLOCK_HEAD, n, out, expected);
    fixed_mul_codes_head_reuse(a, ea, b, eb, n, out, actual);
    CHECK(!memcmp(expected, actual, n * sizeof(*actual)));
}
#endif

int main(void) {
    const uint16_t a[] = {24129, 40787};
    const uint16_t b[] = {65478, 53764};
    const struct fixed_encoding ea[] = {
        {0.0006593391881324351, -23570},
        {0.0006292789475992322, -43969},
    };
    const struct fixed_encoding eb = {3.051804378628731e-05, -32768};
    const struct fixed_encoding out[] = {
        {0.0007770308875478804, -32608},
        {0.0008051639888435602, -33986},
    };
    uint16_t actual[2] = {0, 0};

    for (size_t i = 0; i < 2; ++i)
        fixed_mul_codes(a + i, ea[i], b + i, eb, 1, 1, out[i], actual + i);

#ifdef FIXED_MUL_CODES_MUTATION
    CHECK(actual[0] == 33082);
    CHECK(actual[1] == 32393);
    puts("FIXED_MUL_CODES_MUTATION PASS");
#else
    CHECK(actual[0] == 33081);
    CHECK(actual[1] == 32392);
    puts("FIXED_MUL_CODES_EXACT PASS");
#endif
#ifdef DECODER_BLOCK_FIXED_ROPE_MUL_CACHE
    const struct fixed_encoding cached_ea[] = {
        {0.0006593391881324351, -23570},
        {0.0006292789475992322, -43969},
    };
    const struct fixed_encoding cached_out[] = {
        {0.0007770308875478804, -32608},
        {0.0008051639888435602, -33986},
    };
    for (size_t i = 0; i < 2; ++i) {
        check_head_reuse(cached_ea[i], eb, cached_out[i], 0x12345678u + (uint32_t)i,
                         DECODER_BLOCK_HEAD * 14 + 37);
        check_head_reuse(cached_ea[i], eb, cached_out[i], 0x87654321u + (uint32_t)i,
                         DECODER_BLOCK_HEAD * 2 + 1);
    }
    puts("FIXED_ROPE_MUL_CACHE_EXACT PASS");
#endif
    return 0;
}
