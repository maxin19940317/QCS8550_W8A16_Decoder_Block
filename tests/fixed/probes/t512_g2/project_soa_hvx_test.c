#include "fixed_prefill_kernels.h"
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "fixed_prefill_soa.h"

static uint32_t next_random(uint32_t *state) {
    *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
    return *state;
}

int main(int argc, char **argv) {
    enum { ROWS = 2, OUTPUTS = 64, COUNT = ROWS * OUTPUTS, PASSES = 2048 };
    if (argc != 2) return 2;
    FILE *report = fopen(argv[1], "w");
    if (!report) return 2;
    int32_t partial[COUNT] __attribute__((aligned(128)));
    uint16_t actual[COUNT] __attribute__((aligned(128)));
    uint16_t reference[COUNT] __attribute__((aligned(128)));
    uint16_t actual_stage[COUNT] __attribute__((aligned(128)));
    uint16_t reference_stage[COUNT] __attribute__((aligned(128)));
    int32_t soa_memory[5 * OUTPUTS] __attribute__((aligned(128)));
    struct fixed_prefill_project_channel channel[OUTPUTS];
    const struct fixed_encoding out = {1.0, -32768};
    uint32_t random = 17;
    int failures = 0;
    for (int pass = 0; pass < PASSES; ++pass) {
        for (size_t i = 0; i < OUTPUTS; ++i) {
            const uint64_t high = next_random(&random), low = next_random(&random);
            const uint64_t multiplier = ((high << 32) | low) & ((UINT64_C(1) << 40) - 1);
            channel[i].correction = 0;
            channel[i].blocks = (int32_t)(next_random(&random) % 20001) - 10000;
            channel[i].multiplier = (double)multiplier / 0x1p40;
            channel[i].integer_multiplier = multiplier;
        }
        for (size_t i = 0; i < COUNT; ++i)
            partial[i] = (int32_t)(next_random(&random) % 7800001) - 3900000;
        switch (pass % 8) {
        case 0:
            channel[0].integer_multiplier = UINT64_C(1) << 40;
            channel[0].multiplier = 1.0;
            channel[1].integer_multiplier = 1;
            channel[1].multiplier = 0x1p-40;
            partial[0] = 4194303;
            partial[1] = -4194303;
            break;
        case 1:
            channel[0].integer_multiplier = 0;
            channel[0].multiplier = 0.25;
            partial[1] = 4194304;
            partial[2] = -4194304;
            break;
        case 2:
            partial[OUTPUTS - 1] = INT32_MAX;
            channel[OUTPUTS - 1].blocks = INT64_MAX;
            break;
        case 3:
            partial[OUTPUTS - 1] = INT32_MIN;
            channel[OUTPUTS - 1].blocks = INT64_MIN;
            break;
        case 4:
            partial[OUTPUTS - 1] = INT32_MIN;
            partial[COUNT - 1] = INT32_MIN;
            channel[OUTPUTS - 1].blocks = INT64_MAX / 256 + 1;
            break;
        case 5:
            channel[OUTPUTS - 1].integer_multiplier = 0;
            channel[OUTPUTS - 1].multiplier = NAN;
            break;
        case 6:
            partial[0] = INT32_MAX;
            channel[0].blocks = 100;
            break;
        default:
            channel[0].integer_multiplier = UINT64_C(1) << 32;
            channel[0].multiplier = 0x1p-8;
            partial[0] = 1;
            channel[0].blocks = 0;
            break;
        }
        memset(actual, 0x5a, sizeof(actual));
        memset(reference, 0x5a, sizeof(reference));
        struct project_soa soa = {0};
        if (project_soa_prepare(channel, OUTPUTS, soa_memory, 5 * OUTPUTS, &soa)) {
            fprintf(report, "preparation failed pass=%d\n", pass);
            failures = 1;
            break;
        }
        const int expected = fixed_prefill_project_blocks_prepared(
            partial, ROWS, OUTPUTS, out, channel, reference_stage, COUNT, reference);
        const int got = project_soa_blocks(
            partial, ROWS, OUTPUTS, out, channel, &soa, actual_stage, COUNT, actual);
        if ((expected == 0) != (got == 0) || memcmp(actual, reference, sizeof(actual))) {
            size_t i;
            for (i = 0; i < COUNT && actual[i] == reference[i]; ++i) {}
            fprintf(report, "mismatch pass=%d expected_status=%d status=%d index=%zu",
                    pass, expected, got, i);
            if (i < COUNT)
                fprintf(report, " actual=%u expected=%u", actual[i], reference[i]);
            fputc('\n', report);
            failures = 1;
            break;
        }
    }
    fprintf(report, "SOA_HVX_TEST status=%d passes=%d codes_per_pass=%d\n",
            failures, PASSES, COUNT);
    return fclose(report) || failures ? 1 : 0;
}
