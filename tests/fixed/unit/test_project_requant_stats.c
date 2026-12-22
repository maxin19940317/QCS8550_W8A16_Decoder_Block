#include "fixed_prefill_kernels.h"
#include "fixed_prefill_soa.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static void init_valid_channels(struct fixed_prefill_project_channel *ch, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        ch[i].correction = 0;
        ch[i].blocks = 0;
        ch[i].integer_multiplier = (UINT64_C(1) << 36) + (uint64_t)(i * 17 + 5);
        ch[i].multiplier = (double)ch[i].integer_multiplier / 0x1p40;
    }
}

static void check_invariants(const struct project_requant_stats *s, uint64_t want_total) {
    CHECK(s->total_codes == want_total);
    CHECK(s->vector_all_good + s->vector_with_fallback == s->vector_blocks);
    CHECK(s->invalid_lanes <= s->scalar_executed_lanes);
    CHECK(s->scalar_executed_lanes <= s->total_codes);
    CHECK(s->exact_double_fallbacks <= s->scalar_executed_lanes);
}

int main(void) {
    enum { OUTPUTS = 32 };
    int32_t partial_buf[OUTPUTS + 4] __attribute__((aligned(128)));
    uint16_t actual[OUTPUTS] __attribute__((aligned(128)));
    uint16_t expected[OUTPUTS] __attribute__((aligned(128)));
    uint16_t stage[OUTPUTS] __attribute__((aligned(128)));
    int32_t soa_memory[5 * OUTPUTS] __attribute__((aligned(128)));
    struct fixed_prefill_project_channel channel[OUTPUTS];
    const struct fixed_encoding out = {1.0, -32768};
    struct project_soa soa = {0};
    struct project_requant_stats s = {0};

    /* 1. All-good vector: 0 fallbacks, 0 scalar lanes */
    init_valid_channels(channel, OUTPUTS);
    for (size_t i = 0; i < OUTPUTS; ++i) partial_buf[i] = (int32_t)(i * 13 - 200);
    CHECK(project_soa_prepare(channel, OUTPUTS, soa_memory, 5 * OUTPUTS, &soa) == 0);
    CHECK(fixed_prefill_project_blocks_prepared(partial_buf, 1, OUTPUTS, out, channel,
                                                stage, OUTPUTS, expected) == 0);
    fixed_prefill_project_stats_reset();
    CHECK(project_soa_blocks(partial_buf, 1, OUTPUTS, out, channel, &soa,
                             stage, OUTPUTS, actual) == 0);
    CHECK(!memcmp(actual, expected, sizeof(actual)));
    fixed_prefill_project_requant_stats(&s);
    check_invariants(&s, OUTPUTS);
    CHECK(s.vector_blocks == 1 && s.vector_all_good == 1 && s.vector_with_fallback == 0);
    CHECK(s.invalid_lanes == 0 && s.scalar_executed_lanes == 0 && s.exact_double_fallbacks == 0);

    /* 2. Single invalid lane at adversarial positions 0, 15, 16, 31 */
    const size_t positions[4] = {0, 15, 16, 31};
    for (size_t p = 0; p < 4; ++p) {
        init_valid_channels(channel, OUTPUTS);
        for (size_t i = 0; i < OUTPUTS; ++i) partial_buf[i] = (int32_t)(i * 13 - 200);
        partial_buf[positions[p]] = 1 << 22;  /* out of fast-path bound -> exact double fallback */
        CHECK(project_soa_prepare(channel, OUTPUTS, soa_memory, 5 * OUTPUTS, &soa) == 0);
        CHECK(fixed_prefill_project_blocks_prepared(partial_buf, 1, OUTPUTS, out, channel,
                                                    stage, OUTPUTS, expected) == 0);
        fixed_prefill_project_stats_reset();
        CHECK(project_soa_blocks(partial_buf, 1, OUTPUTS, out, channel, &soa,
                                 stage, OUTPUTS, actual) == 0);
        CHECK(!memcmp(actual, expected, sizeof(actual)));
        fixed_prefill_project_requant_stats(&s);
        check_invariants(&s, OUTPUTS);
        CHECK(s.vector_blocks == 1 && s.vector_all_good == 0 && s.vector_with_fallback == 1);
        CHECK(s.invalid_lanes == 1 && s.scalar_executed_lanes == 32 && s.exact_double_fallbacks == 1);
    }

    /* 3. All-bad vector */
    init_valid_channels(channel, OUTPUTS);
    for (size_t i = 0; i < OUTPUTS; ++i) partial_buf[i] = (1 << 22) + (int32_t)i;
    CHECK(project_soa_prepare(channel, OUTPUTS, soa_memory, 5 * OUTPUTS, &soa) == 0);
    CHECK(fixed_prefill_project_blocks_prepared(partial_buf, 1, OUTPUTS, out, channel,
                                                stage, OUTPUTS, expected) == 0);
    fixed_prefill_project_stats_reset();
    CHECK(project_soa_blocks(partial_buf, 1, OUTPUTS, out, channel, &soa,
                             stage, OUTPUTS, actual) == 0);
    CHECK(!memcmp(actual, expected, sizeof(actual)));
    fixed_prefill_project_requant_stats(&s);
    check_invariants(&s, OUTPUTS);
    CHECK(s.vector_blocks == 1 && s.vector_all_good == 0 && s.vector_with_fallback == 1);
    CHECK(s.invalid_lanes == 32 && s.scalar_executed_lanes == 32 && s.exact_double_fallbacks == 32);

    /* 4. Unaligned partial pointer -> scalar fallback route */
    init_valid_channels(channel, OUTPUTS);
    for (size_t i = 0; i < OUTPUTS; ++i) partial_buf[1 + i] = (int32_t)(i * 11 - 100);
    partial_buf[1 + 7] = 1 << 22;
    CHECK(project_soa_prepare(channel, OUTPUTS, soa_memory, 5 * OUTPUTS, &soa) == 0);
    CHECK(fixed_prefill_project_blocks_prepared(partial_buf + 1, 1, OUTPUTS, out, channel,
                                                stage, OUTPUTS, expected) == 0);
    fixed_prefill_project_stats_reset();
    CHECK(project_soa_blocks(partial_buf + 1, 1, OUTPUTS, out, channel, &soa,
                             stage, OUTPUTS, actual) == 0);
    CHECK(!memcmp(actual, expected, sizeof(actual)));
    fixed_prefill_project_requant_stats(&s);
    check_invariants(&s, OUTPUTS);
    CHECK(s.vector_blocks == 0 && s.vector_all_good == 0 && s.vector_with_fallback == 0);
    CHECK(s.invalid_lanes == 0 && s.scalar_executed_lanes == 32 && s.exact_double_fallbacks == 1);

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE
    /* 5. Direct path (R5-P2-02): all-good, one-bad, all-bad, unaligned */
    init_valid_channels(channel, OUTPUTS);
    for (size_t i = 0; i < OUTPUTS; ++i) partial_buf[i] = (int32_t)(i * 13 - 200);
    CHECK(project_soa_prepare(channel, OUTPUTS, soa_memory, 5 * OUTPUTS, &soa) == 0);
    CHECK(fixed_prefill_project_blocks_prepared(partial_buf, 1, OUTPUTS, out, channel,
                                                stage, OUTPUTS, expected) == 0);
    fixed_prefill_project_stats_reset();
    CHECK(project_soa_blocks_direct(partial_buf, 1, OUTPUTS, out, channel, &soa, actual) == 0);
    CHECK(!memcmp(actual, expected, sizeof(actual)));
    fixed_prefill_project_requant_stats(&s);
    check_invariants(&s, OUTPUTS);
    CHECK(s.vector_blocks == 1 && s.vector_all_good == 1 && s.vector_with_fallback == 0);
    CHECK(s.invalid_lanes == 0 && s.scalar_executed_lanes == 0 && s.exact_double_fallbacks == 0);

    partial_buf[16] = 1 << 22;
    CHECK(fixed_prefill_project_blocks_prepared(partial_buf, 1, OUTPUTS, out, channel,
                                                stage, OUTPUTS, expected) == 0);
    fixed_prefill_project_stats_reset();
    CHECK(project_soa_blocks_direct(partial_buf, 1, OUTPUTS, out, channel, &soa, actual) == 0);
    CHECK(!memcmp(actual, expected, sizeof(actual)));
    fixed_prefill_project_requant_stats(&s);
    check_invariants(&s, OUTPUTS);
    CHECK(s.vector_blocks == 1 && s.vector_all_good == 0 && s.vector_with_fallback == 1);
    CHECK(s.invalid_lanes == 1 && s.scalar_executed_lanes == 32 && s.exact_double_fallbacks == 1);

    for (size_t i = 0; i < OUTPUTS; ++i) partial_buf[1 + i] = (int32_t)(i * 11 - 100);
    partial_buf[1 + 7] = 1 << 22;
    CHECK(fixed_prefill_project_blocks_prepared(partial_buf + 1, 1, OUTPUTS, out, channel,
                                                stage, OUTPUTS, expected) == 0);
    fixed_prefill_project_stats_reset();
    CHECK(project_soa_blocks_direct(partial_buf + 1, 1, OUTPUTS, out, channel, &soa, actual) == 0);
    CHECK(!memcmp(actual, expected, sizeof(actual)));
    fixed_prefill_project_requant_stats(&s);
    check_invariants(&s, OUTPUTS);
    CHECK(s.vector_blocks == 0 && s.scalar_executed_lanes == 32 && s.exact_double_fallbacks == 1);
#endif

    puts("PROJECT_REQUANT_STATS_UNIT PASS");
    return 0;
}
