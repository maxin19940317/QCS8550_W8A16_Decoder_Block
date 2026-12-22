#include "fixed_kernels.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

enum { LUT_SIZE = 65536 };
static uint16_t table[LUT_SIZE];

static int check_table(float multiplier, struct fixed_encoding qk, struct fixed_encoding scaled,
                       struct fixed_encoding mask, struct fixed_encoding masked, int apply_mask) {
    const uint16_t mask_code = (uint16_t)fixed_quantize(0.0f, mask, 65535);
    CHECK(fixed_decode_attention_score_table(multiplier, qk, scaled, mask_code, mask, masked, apply_mask, table) == 0);
    for (uint32_t i = 0; i < LUT_SIZE; ++i) {
        const uint16_t code = (uint16_t)i;
        uint16_t expected;
        fixed_mul(&code, qk, &multiplier, 1, 1, scaled, &expected);
        if (apply_mask) fixed_add(&expected, scaled, &mask_code, mask, 1, 1, masked, &expected);
        CHECK(table[i] == expected);
    }
    return 0;
}

int main(void) {
    const struct fixed_encoding qk = {0.0007, -32768};
    const struct fixed_encoding scaled = {0.0005, -32768};
    const struct fixed_encoding mask = {0.0005, -32768};
    const struct fixed_encoding masked = {0.0005, -32768};
    CHECK(check_table(0.125f, qk, scaled, mask, masked, 0) == 0);
    CHECK(check_table(0.125f, qk, scaled, mask, masked, 1) == 0);
    CHECK(fixed_decode_attention_score_table(NAN, qk, scaled, 0, mask, masked, 0, table) != 0);
    CHECK(fixed_decode_attention_score_table(1.0f, qk, scaled, 0, mask, masked, 2, table) != 0);
    CHECK(fixed_decode_attention_score_table(1.0f, qk, scaled, 0, mask, masked, 0, NULL) != 0);
    puts("fixed decode attention scale/mask LUT: PASS");
    return 0;
}
