#include "../../../src/fixed/dsp/fixed_prefill.c"
#include <stdio.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "cold-counts line=%d: %s\n", __LINE__, #c); return 1; } } while (0)
static struct decoder_fixed_rms_sample counters;
uint64_t fixed_ticks[FIXED_SEGMENT_COUNT], fixed_mark;
uint64_t fixed_ticks_now(void) { static uint64_t tick; return ++tick; }
void fixed_prefill_rms_diagnostic_stage(unsigned stage) { (void)stage; }
struct decoder_fixed_rms_sample *fixed_prefill_rms_diagnostic_slot(void) { return &counters; }
static uint16_t x[HIDDEN] __attribute__((aligned(128))), y[HIDDEN] __attribute__((aligned(128)));
static uint16_t expected[HIDDEN] __attribute__((aligned(128)));
static double gamma[HIDDEN], bias[HIDDEN];
static float gf[HIDDEN] __attribute__((aligned(128))), bf[HIDDEN] __attribute__((aligned(128)));

int main(void) {
    struct fixed_prefill_rms_work work = {x, gamma, bias, gf, bf, {1, 0}, {1, -30000}, 1, y};
    for (size_t i = 0; i < HIDDEN; ++i) { x[i] = 123; bias[i] = .25; }
    for (int mode = 0; mode < 3; ++mode) {
        if (mode >= 1) bias[32] = 0;
        if (mode == 2) bias[31] = bias[64] = 0;
        for (size_t i = 0; i < HIDDEN; ++i) {
#ifdef DECODER_BLOCK_FIXED_T512_RMS_CENTERED
            bf[i] = (float)bias[i];
#else
            bf[i] = (float)(bias[i] + 30000);
#endif
        }
        memset(&counters, 0, sizeof counters);
        CHECK(!fixed_rmsnorm(x, work.in, gamma, bias, HIDDEN, work.epsilon, work.out, expected));
        CHECK(!fixed_prefill_rms_part(&work, 0, 1));
        CHECK(!memcmp(y, expected, sizeof y));
        const unsigned failed = mode == 2 ? 3 : (unsigned)mode;
        CHECK(counters.rows == 1 && counters.whole_rows == 0 && counters.fallback_lanes == failed);
#ifdef DECODER_BLOCK_FIXED_T512_RMS_EXACT_ROOT_ONCE
        CHECK(counters.exact_roots == 1);
#else
        CHECK(counters.exact_roots == (unsigned)(mode != 0));
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK
        CHECK(counters.helper_calls == failed && counters.empty_helpers == 0);
        CHECK(counters.skipped_helpers == (unsigned)(mode != 0));
#else
        CHECK(counters.helper_calls == (unsigned)(mode * 2));
        CHECK(counters.empty_helpers == (unsigned)(mode != 0) && counters.skipped_helpers == 0);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK
        CHECK(counters.inspected_lanes == failed);
#else
        CHECK(counters.inspected_lanes == 32 * counters.helper_calls);
#endif
    }
    puts("RMS_COLD_COUNTS PASS all_safe_root_zero=1 high_only=1 lazy_root_once=1");
    return 0;
}
