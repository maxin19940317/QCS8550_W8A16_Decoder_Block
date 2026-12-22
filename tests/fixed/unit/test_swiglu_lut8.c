/* Include the implementation to test the private lookup on Host as well as V73. */
#include "fixed_prefill_kernels.c"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line=%d: %s\n", __LINE__, #x); exit(1); } } while (0)
enum { N = 65536 };
static uint16_t table[N] __attribute__((aligned(128)));
static uint16_t gate[N] __attribute__((aligned(128)));
static uint16_t up[N] __attribute__((aligned(128)));
static uint16_t actual[N + 64] __attribute__((aligned(128)));
static uint16_t expected[N] __attribute__((aligned(128)));
static uint16_t lookup[64] __attribute__((aligned(128)));
static unsigned long compared;

static void compare(size_t n, struct fixed_encoding a, struct fixed_encoding b,
                    struct fixed_encoding out) {
    actual[n] = 0x7bcd;
    CHECK(!fixed_prefill_swiglu_codes(gate, up, n, table, a, b, out, expected));
    CHECK(!fixed_prefill_swiglu_hvx(gate, up, n, table, a, b, out, actual));
    for (size_t i = 0; i < n; ++i) {
        if (actual[i] != expected[i]) {
            fprintf(stderr, "mismatch i=%zu gate=%u up=%u expected=%u actual=%u\n",
                    i, gate[i], up[i], expected[i], actual[i]);
            exit(1);
        }
    }
    CHECK(actual[n] == 0x7bcd);
    compared += (unsigned long)n;
}

int main(void) {
    const uint16_t endian = 1;
    CHECK(*(const unsigned char *)&endian == 1);
    const struct fixed_encoding a[] = {
        {0.5, -32768}, {0.001, -12345}, {0x1p-120, -32768},
        {2.0, -65535}, {1.0, 0}, {0.5, -32768}
    };
    const struct fixed_encoding b[] = {
        {1.0, -32768}, {0.002, -54321}, {0x1p-120, -32768},
        {2.0, 0}, {1.0, 0}, {1.0, 0}
    };
    const struct fixed_encoding out[] = {
        {1.0, -32768}, {0.0007, -34305}, {1.0, -7},
        {1.0, -65535}, {1.0, 0}, {1.0, -32768}
    };
    /* Odd multiplier is a permutation of all 16-bit codes: no skipped indices. */
    for (unsigned pass = 0; pass < 3; ++pass) {
        for (size_t i = 0; i < N; ++i) {
            table[i] = (uint16_t)(i * 40503u + 71u);
            gate[i] = pass == 0 ? (uint16_t)i : pass == 1 ?
                (uint16_t)(65535u - i) : (uint16_t)(i * 25173u + 13849u);
            up[i] = (uint16_t)(i * 109u + 32767u);
        }
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT8
        for (size_t i = 0; i < N; i += 64) {
            swiglu_lut8_64(gate + i, table, lookup);
            for (size_t j = 0; j < 64; ++j) CHECK(lookup[j] == table[gate[i + j]]);
        }
#else
        (void)lookup;
#endif
        for (size_t e = 0; e < sizeof(a) / sizeof(a[0]); ++e)
            compare(N, a[e], b[e], out[e]);
    }
    /* Half ties, signed product guard +/-2^30 and saturation neighbors. */
    const uint16_t edge[] = {0, 1, 2, 16383, 16384, 32766, 32767,
                            32768, 32769, 32770, 65533, 65534, 65535};
    for (size_t i = 0; i < N; ++i) table[i] = (uint16_t)i;
    for (size_t i = 0; i < 169; ++i) {
        gate[i] = edge[i / 13]; up[i] = edge[i % 13];
    }
    for (size_t e = 0; e < sizeof(a) / sizeof(a[0]); ++e)
        for (size_t n = 1; n <= 169; ++n) compare(n, a[e], b[e], out[e]);
    /* Generated SiLU table also retains its intermediate sigmoid encoding. */
    CHECK(!fixed_prefill_silu_table((struct fixed_encoding){0.001, -32768},
        (struct fixed_encoding){1.0 / 65535, 0}, a[1], table, N));
    compare(N, a[1], b[1], out[1]);
    actual[0] = 4321;
    CHECK(fixed_prefill_swiglu_hvx(gate, up, 64, table, a[0], b[0],
                                 (struct fixed_encoding){NAN, 0}, actual) == -1);
    CHECK(actual[0] == 4321);
    CHECK(fixed_prefill_swiglu_hvx(gate, up, 0, table, a[0], b[0], out[0], actual) == -1);
#ifdef __hexagon__
    CHECK(fixed_prefill_swiglu_hvx(gate + 1, up, 64, table, a[0], b[0], out[0], actual) == -1);
    CHECK(actual[0] == 4321);
#endif
    printf("SWIGLU_LUT8 PASS lookup_indices=%u product_codes=%lu mismatch=0\n",
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT8
           196608u,
#else
           0u,
#endif
           compared);
    return 0;
}
