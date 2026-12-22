#include "fixed_prefill_kernels.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static uint16_t map[131072];

int main(void) {
    const struct fixed_encoding enc = {1.0, -32768};
    const struct fixed_encoding trig = {1.0, -32768};
    const struct fixed_rope_encodings e = {
        enc, enc, enc, trig, trig, enc, enc, enc, FIXED_ROPE_ROW_MAJOR
    };
    uint16_t x[64] __attribute__((aligned(128)));
    uint16_t c[64] __attribute__((aligned(128)));
    uint16_t s[64] __attribute__((aligned(128)));
    uint16_t exact[64] __attribute__((aligned(128)));
    uint16_t mapped[64] __attribute__((aligned(128)));
    float sign[64];

    /* 1. R4-P1-02 minimal reproducer: non-uniform sign with real-sign LUT */
    for (int i = 0; i < 64; ++i) {
        x[i] = 42768; c[i] = 32768; s[i] = 32769;
        sign[i] = i < 32 ? -0.5f : 0.5f;
    }
    sign[1] = -1.0f;
    sign[33] = 1.0f;
    CHECK(fixed_prefill_rope_map_signs(enc, enc, enc, sign[0], sign[32], map) == 0);
    CHECK(fixed_prefill_rope_rows(x, 1, 1, c, s, sign, &e, exact) == 0);
    CHECK(fixed_prefill_rope_rows_mapped_signs(x, 1, 1, c, s, sign, &e, map, sign[0], sign[32], mapped) == 0);
    for (int i = 0; i < 64; ++i) {
        if (exact[i] != mapped[i]) {
            fprintf(stderr, "mixed sign mismatch lane=%d sign=%g exact=%u mapped=%u\n",
                    i, sign[i], exact[i], mapped[i]);
            return 1;
        }
    }

    /* 2. Uniform real-sign LUT (actual quantized +/-0.99998474f) + in-place row-major */
    for (int i = 0; i < 64; ++i) {
        x[i] = (uint16_t)(1000 + i * 977);
        c[i] = (uint16_t)(30000 + i * 71);
        s[i] = (uint16_t)(31000 + i * 53);
        sign[i] = i < 32 ? -0.9999847412109375f : 0.9999847412109375f;
    }
    CHECK(fixed_prefill_rope_map_signs(enc, enc, enc, sign[0], sign[32], map) == 0);
    CHECK(fixed_prefill_rope_rows(x, 1, 1, c, s, sign, &e, exact) == 0);
    memcpy(mapped, x, sizeof(mapped));
    CHECK(fixed_prefill_rope_rows_mapped_signs(mapped, 1, 1, c, s, sign, &e, map, sign[0], sign[32], mapped) == 0);
    CHECK(!memcmp(exact, mapped, sizeof(exact)));

    /* 3. Legacy +/-1.0f map API contract preserved */
    for (int i = 0; i < 64; ++i) sign[i] = i < 32 ? -1.0f : 1.0f;
    CHECK(fixed_prefill_rope_map(enc, enc, enc, map) == 0);
    CHECK(fixed_prefill_rope_rows(x, 1, 1, c, s, sign, &e, exact) == 0);
    CHECK(fixed_prefill_rope_rows_mapped(x, 1, 1, c, s, sign, &e, map, mapped) == 0);
    CHECK(!memcmp(exact, mapped, sizeof(exact)));

    puts("R4_ROPE_MIXED_SIGN PASS");
    return 0;
}
