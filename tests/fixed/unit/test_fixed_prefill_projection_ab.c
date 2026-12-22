#include "fixed_prefill_kernels.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

#ifdef PROJECTION_TEST_WRAP_ALLOC
static int fail_at = -1, allocations;
void *__real_malloc(size_t size);
void *__wrap_malloc(size_t size) {
    if (allocations++ == fail_at) return NULL;
    return __real_malloc(size);
}
#endif

#ifdef PROJECTION_TEST_HVX_DEVICE
int main(int argc, char **argv) {
    enum { ROWS = 1, OUTPUTS = 257, COUNT = ROWS * OUTPUTS };
    CHECK(argc == 2);
#else
int main(void) {
    enum { ROWS = 64, OUTPUTS = 257, COUNT = ROWS * OUTPUTS };
#endif
    int64_t sum[COUNT];
    int32_t row_sum[OUTPUTS];
    float scale[OUTPUTS];
    uint16_t output[COUNT], before[COUNT];
    uint32_t random = 17;
    for (size_t col = 0; col < OUTPUTS; ++col) {
        random = random * UINT32_C(1664525) + UINT32_C(1013904223);
        row_sum[col] = (int32_t)(random % 20001) - 10000;
        scale[col] = (float)(1 + (random % 10000)) / 16777216.0f;
    }
    for (size_t i = 0; i < COUNT; ++i) {
        random = random * UINT32_C(1664525) + UINT32_C(1013904223);
        sum[i] = (int64_t)(random % 2000000001u) - 1000000000;
    }
    row_sum[0] = 1008;
    scale[0] = 1.8883657730839332e-06f;
    sum[0] = 87502292;
    const struct fixed_encoding in = {0.03349481150507927, -3852};
    const struct fixed_encoding out = {0.0006013261736370623, -23270};
    CHECK(fixed_prefill_project_codes(sum, row_sum, scale, ROWS, OUTPUTS, in, out, output) == 0);
    CHECK(output[0] == 32065);
#ifndef PROJECTION_TEST_HVX_DEVICE
    CHECK(fwrite(output, sizeof(*output), COUNT, stdout) == COUNT);
#endif

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE
    struct fixed_prefill_project_channel channel[OUTPUTS];
    uint16_t workspace[COUNT], cached[COUNT];
    CHECK(fixed_prefill_project_prepare(row_sum, scale, OUTPUTS, in, out, channel) == 0);
    CHECK(fixed_prefill_project_prepared(sum, ROWS, OUTPUTS, out, channel, workspace, COUNT, cached) == 0);
    CHECK(!memcmp(output, cached, sizeof(output)));
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    int32_t partial[COUNT];
    for (size_t i = 0; i < COUNT; ++i) {
        const int64_t value = sum[i] >> 8;
        CHECK(value >= INT32_MIN && value <= INT32_MAX);
        partial[i] = (int32_t)value;
    }
    CHECK(fixed_prefill_project_blocks_prepared(partial, ROWS, OUTPUTS, out, channel,
                                                workspace, COUNT, cached) == 0);
    CHECK(!memcmp(output, cached, sizeof(output)));
    memcpy(cached, output, sizeof(cached));
    const double saved_multiplier = channel[OUTPUTS - 1].multiplier;
    const uint64_t saved_integer = channel[OUTPUTS - 1].integer_multiplier;
    channel[OUTPUTS - 1].multiplier = NAN;
    channel[OUTPUTS - 1].integer_multiplier = 0;
    CHECK(fixed_prefill_project_blocks_prepared(partial, ROWS, OUTPUTS, out, channel,
                                                workspace, COUNT, cached) != 0);
    CHECK(!memcmp(output, cached, sizeof(output)));
    channel[OUTPUTS - 1].multiplier = saved_multiplier;
    channel[OUTPUTS - 1].integer_multiplier = saved_integer;
    const int64_t saved_blocks = channel[OUTPUTS - 1].blocks;
    channel[OUTPUTS - 1].blocks = INT64_MAX;
    CHECK(fixed_prefill_project_blocks_prepared(partial, ROWS, OUTPUTS, out, channel,
                                                workspace, COUNT, cached) != 0);
    CHECK(!memcmp(output, cached, sizeof(output)));
    channel[OUTPUTS - 1].blocks = saved_blocks;
    const int32_t saved_partial = partial[OUTPUTS - 1];
    partial[OUTPUTS - 1] = INT32_MAX;
    channel[OUTPUTS - 1].blocks = INT64_MAX;
    CHECK(fixed_prefill_project_blocks_prepared(partial, ROWS, OUTPUTS, out, channel,
                                                workspace, COUNT, cached) != 0);
    CHECK(!memcmp(output, cached, sizeof(output)));
    partial[OUTPUTS - 1] = INT32_MIN;
    channel[OUTPUTS - 1].blocks = INT64_MIN;
    CHECK(fixed_prefill_project_blocks_prepared(partial, ROWS, OUTPUTS, out, channel,
                                                workspace, COUNT, cached) != 0);
    CHECK(!memcmp(output, cached, sizeof(output)));
    partial[OUTPUTS - 1] = saved_partial;
    channel[OUTPUTS - 1].blocks = saved_blocks;
    {
        int32_t edge_partial = INT32_MIN;
        int64_t edge_sum = (int64_t)edge_partial * 256;
        struct fixed_prefill_project_channel edge = channel[0];
        uint16_t edge_stage, edge_actual, edge_reference, reference_stage;
        edge.blocks = INT64_MAX / 256 + 1;
        CHECK(fixed_prefill_project_prepared(&edge_sum, 1, 1, out, &edge,
                                              &reference_stage, 1, &edge_reference) == 0);
        CHECK(fixed_prefill_project_blocks_prepared(&edge_partial, 1, 1, out, &edge,
                                                     &edge_stage, 1, &edge_actual) == 0);
        CHECK(edge_actual == edge_reference);
        edge_partial = INT32_MAX;
        edge_sum = (int64_t)edge_partial * 256;
        edge.blocks = INT64_MIN / 256 - 1;
        CHECK(fixed_prefill_project_prepared(&edge_sum, 1, 1, out, &edge,
                                              &reference_stage, 1, &edge_reference) == 0);
        CHECK(fixed_prefill_project_blocks_prepared(&edge_partial, 1, 1, out, &edge,
                                                     &edge_stage, 1, &edge_actual) == 0);
        CHECK(edge_actual == edge_reference);
    }
#endif
    memcpy(cached, output, sizeof(cached));
    CHECK(fixed_prefill_project_prepared(sum, ROWS, OUTPUTS, out, channel, cached, COUNT, cached) != 0);
    CHECK(!memcmp(output, cached, sizeof(output)));
    CHECK(fixed_prefill_project_prepared(sum, ROWS, OUTPUTS, out, channel, workspace, COUNT - 1, cached) != 0);
    CHECK(!memcmp(output, cached, sizeof(output)));
    const int64_t last_sum = sum[COUNT - 1];
    const int64_t last_blocks = channel[OUTPUTS - 1].blocks;
    sum[COUNT - 1] = INT64_MIN;
    channel[OUTPUTS - 1].blocks = -1;
    CHECK(fixed_prefill_project_prepared(sum, ROWS, OUTPUTS, out, channel, workspace, COUNT, cached) != 0);
    CHECK(!memcmp(output, cached, sizeof(output)));
    sum[COUNT - 1] = last_sum;
    channel[OUTPUTS - 1].blocks = last_blocks;
#endif

    for (size_t i = 0; i < COUNT; ++i) before[i] = (uint16_t)(i * 13);
    memcpy(output, before, sizeof(output));
    const float saved_scale = scale[OUTPUTS - 1];
    scale[OUTPUTS - 1] = NAN;
    CHECK(fixed_prefill_project_codes(sum, row_sum, scale, ROWS, OUTPUTS, in, out, output) != 0);
    CHECK(!memcmp(output, before, sizeof(output)));
    scale[OUTPUTS - 1] = saved_scale;
    sum[COUNT - 1] = INT64_MAX;
    row_sum[OUTPUTS - 1] = -1;
    CHECK(fixed_prefill_project_codes(sum, row_sum, scale, ROWS, OUTPUTS, in, out, output) != 0);
    CHECK(!memcmp(output, before, sizeof(output)));
    CHECK(fixed_prefill_project_codes(sum, row_sum, scale, ROWS, OUTPUTS,
                                      (struct fixed_encoding){1e300, -3852},
                                      (struct fixed_encoding){1e-300, -23270}, output) != 0);
    CHECK(!memcmp(output, before, sizeof(output)));
#ifdef PROJECTION_TEST_WRAP_ALLOC
    for (int failure = 0; failure < 2; ++failure) {
        allocations = 0;
        fail_at = failure;
        CHECK(fixed_prefill_project_codes(sum, row_sum, scale, ROWS, OUTPUTS, in, out, output) != 0);
        CHECK(!memcmp(output, before, sizeof(output)));
    }
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_INTEGER
    {
#ifdef PROJECTION_TEST_WRAP_ALLOC
        fail_at = -1;
#endif
        int64_t products[OUTPUTS];
        int32_t corrections[OUTPUTS] = {0};
        float multipliers[OUTPUTS];
        uint16_t actual[OUTPUTS];
        const struct fixed_encoding unit = {1.0, 0};
        uint64_t fast, fallback;
        fixed_prefill_project_stats_reset();
        for (int pass = 0; pass < 1000; ++pass) {
            for (size_t i = 0; i < OUTPUTS; ++i) {
                random = random * UINT32_C(1664525) + UINT32_C(1013904223);
                const int32_t blocks = (int32_t)(random & UINT32_C(0x7fffff)) - 4194304;
                products[i] = (int64_t)blocks * 256;
                random = random * UINT32_C(1664525) + UINT32_C(1013904223);
                multipliers[i] = ldexpf(1.0f + (float)(random & 65535) / 65536.0f,
                                        (int)(random % 42) - 39);
            }
            products[0] = 256;
            multipliers[0] = 0x1.fep-10f;
            products[1] = -256;
            multipliers[1] = nextafterf(0x1.fep-10f, INFINITY);
            products[2] = 256;
            multipliers[2] = nextafterf(0x1.fep-10f, 0.0f);
            CHECK(fixed_prefill_project_codes(products, corrections, multipliers, 1, OUTPUTS,
                                              unit, unit, actual) == 0);
            for (size_t i = 0; i < OUTPUTS; ++i) {
                const double value = (double)products[i] * (double)multipliers[i];
                const double code = floor(floor(value * 256.0 + 0.5) / 256.0 + 0.5);
                const uint16_t expected = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
                CHECK(actual[i] == expected);
            }
        }
        const struct fixed_encoding inputs[] = {
            {0.03349481150507927, -3852}, {0.000702570891007781, -26969},
            {1e-120, -65535}, {1e120, 0}
        };
        const struct fixed_encoding outputs[] = {
            {0.0006013261736370623, -23270}, {0.00014188297791406512, -30356},
            {1e-100, -1}, {1e120, -65535}
        };
        for (size_t pair = 0; pair < sizeof inputs / sizeof inputs[0]; ++pair) {
            for (int pass = 0; pass < 250; ++pass) {
                for (size_t i = 0; i < OUTPUTS; ++i) {
                    random = random * UINT32_C(1664525) + UINT32_C(1013904223);
                    products[i] = ((int64_t)(random & UINT32_C(0x7fffff)) - 4194304) * 256;
                    random = random * UINT32_C(1664525) + UINT32_C(1013904223);
                    corrections[i] = (int32_t)(random % 2001) - 1000;
                    multipliers[i] = ldexpf(1.0f + (float)(random & 65535) / 65536.0f,
                                            (int)(random % 35) - 30);
                }
                CHECK(fixed_prefill_project_codes(products, corrections, multipliers, 1, OUTPUTS,
                                                  inputs[pair], outputs[pair], actual) == 0);
                for (size_t i = 0; i < OUTPUTS; ++i) {
                    const int64_t correction = (int64_t)corrections[i] * inputs[pair].offset;
                    const int64_t acc = ((products[i] >> 8) + ((correction + 127) >> 8)) * 256;
                    const double multiplier = (double)multipliers[i] * inputs[pair].scale / outputs[pair].scale;
                    const double value = (double)acc * multiplier;
                    const double code = floor(floor(value * 256.0 + 0.5) / 256.0 + 0.5) - outputs[pair].offset;
                    const uint16_t expected = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
                    CHECK(actual[i] == expected);
                }
            }
        }
        fixed_prefill_project_stats(&fast, &fallback);
        CHECK(fast && fallback);
#ifdef PROJECTION_TEST_HVX_DEVICE
        FILE *report = fopen(argv[1], "w");
        CHECK(report);
        CHECK(fprintf(report, "HVX_PROJECTION_BOUNDARY PASS codes=%u fast=%llu fallback=%llu\n",
                      2000u * OUTPUTS, (unsigned long long)fast, (unsigned long long)fallback) > 0);
        CHECK(fclose(report) == 0);
#endif
    }
#endif
    return 0;
}
