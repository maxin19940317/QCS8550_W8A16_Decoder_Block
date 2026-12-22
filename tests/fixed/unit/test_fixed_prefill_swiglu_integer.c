#include "fixed_prefill_kernels.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
enum { COUNT = 512 * 4864, RANDOM_COUNT = 65536 };

static void read_exact(const char *path, uint16_t *data, size_t count) {
    FILE *f = fopen(path, "rb");
    CHECK(f && fread(data, sizeof(*data), count, f) == count && fgetc(f) == EOF);
    CHECK(!fclose(f));
}

static void synthetic(void) {
    static uint16_t gate[RANDOM_COUNT], up[RANDOM_COUNT], table[65536], expected[RANDOM_COUNT], actual[RANDOM_COUNT];
    uint32_t seed = 0x18273645;
    for (size_t i = 0; i < RANDOM_COUNT; ++i) {
        table[i] = (uint16_t)i;
        seed = seed * 1664525u + 1013904223u;
        gate[i] = (uint16_t)(seed >> 16);
        seed = seed * 1664525u + 1013904223u;
        up[i] = (uint16_t)(seed >> 16);
    }
    const struct fixed_encoding a[] = {
        {0.5, -32768}, {0.001, -12345}, {0x1p-120, -32768}, {2.0, -65535}
    };
    const struct fixed_encoding b[] = {
        {1.0, -32768}, {0.002, -54321}, {0x1p-120, -32768}, {2.0, 0}
    };
    const struct fixed_encoding out[] = {
        {1.0, -32768}, {0.0007, -34305}, {1.0, -7}, {1.0, -65535}
    };
    uint64_t fast, fallback;
    fixed_prefill_swiglu_stats_reset();
    for (size_t i = 0; i < sizeof(a) / sizeof(a[0]); ++i) {
        CHECK(!fixed_prefill_swiglu_codes(gate, up, RANDOM_COUNT, table, a[i], b[i], out[i], expected));
        CHECK(!fixed_prefill_swiglu_hvx(gate, up, RANDOM_COUNT, table, a[i], b[i], out[i], actual));
        CHECK(!memcmp(expected, actual, sizeof(expected)));
    }
    fixed_prefill_swiglu_stats(&fast, &fallback);
    CHECK(fast && fallback && fast + fallback == 4 * RANDOM_COUNT);
    actual[0] = 1234;
    CHECK(fixed_prefill_swiglu_hvx(gate, up, 1, table, a[0], b[0],
                                   (struct fixed_encoding){NAN, 0}, actual) != 0 && actual[0] == 1234);
    printf("synthetic: fast=%llu fallback=%llu zero differences\n",
           (unsigned long long)fast, (unsigned long long)fallback);
}

int main(int argc, char **argv) {
    if (argc == 1) { synthetic(); return 0; }
    CHECK(argc == 14);
    struct fixed_encoding enc[5];
    for (int i = 0; i < 5; ++i) {
        enc[i].scale = strtod(argv[4 + 2 * i], NULL);
        enc[i].offset = (int32_t)strtol(argv[5 + 2 * i], NULL, 10);
    }
    uint16_t *gate = malloc((size_t)COUNT * sizeof(*gate));
    uint16_t *up = malloc((size_t)COUNT * sizeof(*up));
    uint16_t *expected = malloc((size_t)COUNT * sizeof(*expected));
    uint16_t *actual = malloc((size_t)COUNT * sizeof(*actual));
    uint16_t *table = malloc(65536 * sizeof(*table));
    CHECK(gate && up && expected && actual && table);
    read_exact(argv[1], gate, COUNT);
    read_exact(argv[2], up, COUNT);
    read_exact(argv[3], expected, COUNT);
    CHECK(!fixed_prefill_silu_table(enc[0], enc[1], enc[2], table, 65536));
    fixed_prefill_swiglu_stats_reset();
    CHECK(!fixed_prefill_swiglu_hvx(gate, up, COUNT, table, enc[2], enc[3], enc[4], actual));
    size_t mismatch = 0, first = COUNT;
    for (size_t i = 0; i < COUNT; ++i)
        if (actual[i] != expected[i]) { if (!mismatch) first = i; ++mismatch; }
    uint64_t fast, fallback;
    fixed_prefill_swiglu_stats(&fast, &fallback);
    printf("full T512: codes=%u mismatch=%zu first=%zu fast=%llu fallback=%llu\n", COUNT, mismatch, first,
           (unsigned long long)fast, (unsigned long long)fallback);
    CHECK(!mismatch && fast + fallback == COUNT && fast);
    synthetic();
    free(table); free(actual); free(expected); free(up); free(gate);
    return 0;
}
