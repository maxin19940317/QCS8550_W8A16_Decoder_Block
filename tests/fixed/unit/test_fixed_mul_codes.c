#include "fixed_kernels.h"

#include <stdio.h>
#include <stdlib.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition); \
        exit(1); \
    } \
} while (0)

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
    return 0;
}
