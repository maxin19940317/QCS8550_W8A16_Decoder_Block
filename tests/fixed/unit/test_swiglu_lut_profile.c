#include "fixed_prefill_kernels.c"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line=%d: %s\n", __LINE__, #x); exit(1); } } while (0)
static uint16_t table[65536] __attribute__((aligned(128)));
static uint16_t gate[4161] __attribute__((aligned(128)));
static uint16_t up[4161] __attribute__((aligned(128)));
static uint16_t actual[4161] __attribute__((aligned(128)));
static uint16_t expected[4161] __attribute__((aligned(128)));
static uint64_t clock_ticks, recorded[5];
static unsigned records;

/* Deterministic hooks validate accounting, not target performance. */
uint64_t fixed_prefill_swiglu_lut_now(void) { clock_ticks += 10; return clock_ticks; }
void fixed_prefill_swiglu_lut_record(uint64_t lookup, uint64_t math, uint64_t fallback,
                                    uint64_t samples, uint64_t rejected_blocks) {
    recorded[0] = lookup; recorded[1] = math; recorded[2] = fallback;
    recorded[3] = samples; recorded[4] = rejected_blocks; ++records;
}

int main(void) {
    const struct fixed_encoding a = {0.5, 0}, b = {1.0, 0}, out = {1.0, 0};
    for (size_t i = 0; i < 65536; ++i) table[i] = (uint16_t)i;
    for (unsigned reject = 0; reject < 2; ++reject) {
        for (size_t i = 0; i < 4161; ++i) { gate[i] = (uint16_t)(2 * (i % 128) + reject); up[i] = 1; }
        CHECK(!fixed_prefill_swiglu_codes(gate, up, 4161, table, a, b, out, expected));
        CHECK(!fixed_prefill_swiglu_hvx(gate, up, 4161, table, a, b, out, actual));
        CHECK(!memcmp(actual, expected, sizeof actual));
        /* 65 full blocks: sample blocks zero and 64; the last code is scalar tail. */
        CHECK(records == reject + 1 && recorded[0] == 20 && recorded[1] == 20);
        CHECK(recorded[2] == reject * 20 && recorded[3] == 2 && recorded[4] == reject * 2);
    }
    CHECK(!fixed_prefill_swiglu_hvx(gate, up, 63, table, a, b, out, actual));
    CHECK(records == 3 && recorded[0] == 0 && recorded[1] == 0 && recorded[2] == 0 && recorded[3] == 0);
    CHECK(!fixed_prefill_swiglu_hvx(gate, up, 64, table,
          (struct fixed_encoding){2.0, 0}, b, out, actual));
    CHECK(records == 3); /* multiplier-disabled path is deliberately not sampled. */
    puts("SWIGLU_LUT_PROFILE PASS exact=8322 sampled_blocks=4 rejected_blocks=2 fake_clock=1");
    return 0;
}
