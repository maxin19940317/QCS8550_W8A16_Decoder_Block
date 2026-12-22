#include "fixed_prefill_hmx.h"
#include "fixed_prefill_kernels.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum { ALIGN = 128 };
static int64_t scalar_dot(const int8_t *weight, const uint16_t *input, int width);

static void read_exact(const char *directory, const char *name, void *data, size_t bytes) {
    char path[1024];
    CHECK(snprintf(path, sizeof path, "%s/%s", directory, name) > 0);
    FILE *file = fopen(path, "rb");
    CHECK(file != NULL);
    CHECK(fread(data, 1, bytes, file) == bytes);
    CHECK(fgetc(file) == EOF);
    CHECK(fclose(file) == 0);
}

#ifdef FIXED_PREFILL_HMX_PROBE_CROP
static const int widths[FIXED_PREFILL_OPS] = {128, 128, 128, 128, 128, 128, 128};
static const int outputs[FIXED_PREFILL_OPS] = {32, 32, 32, 32, 32, 32, 32};
#else
static const int widths[FIXED_PREFILL_OPS] = {896, 896, 896, 896, 896, 896, 4864};
static const int outputs[FIXED_PREFILL_OPS] = {896, 128, 128, 896, 4864, 4864, 896};
#endif

static void *aligned_zero(size_t bytes) {
    void *p = NULL;
    CHECK(posix_memalign(&p, ALIGN, bytes) == 0);
    memset(p, 0, bytes);
    return p;
}

static void make_weights(int8_t *weights[FIXED_PREFILL_OPS]) {
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        const size_t bytes = (size_t)widths[op] * (size_t)outputs[op];
        weights[op] = aligned_zero(bytes);
#ifdef FIXED_PREFILL_HMX_PROBE_CROP
        for (int n = 0; n < outputs[op]; ++n)
            for (int k = 0; k < widths[op]; ++k)
                weights[op][(size_t)n * widths[op] + k] =
                    (int8_t)(((op * 29 + n * 13 + k * 7) % 255) - 127);
        weights[op][0] = INT8_MIN;
        weights[op][bytes - 1] = INT8_MAX;
#else
        for (int n = 0; n < outputs[op]; ++n) {
            weights[op][(size_t)n * widths[op]] = INT8_MIN;
            weights[op][(size_t)n * widths[op] + widths[op] - 1] = INT8_MAX;
        }
#endif
    }
}

static void free_weights(int8_t *weights[FIXED_PREFILL_OPS]) {
    for (int op = FIXED_PREFILL_OPS - 1; op >= 0; --op) free(weights[op]);
}

#ifdef FIXED_PREFILL_HMX_PLAN_TEST
static void test_vtcm_plan(void) {
    enum { ACT = 64 * 32, TILE_WIDTH = 4864 };
    const size_t plane = (size_t)TILE_WIDTH / 32 * ACT;
    const size_t stride = 2 * plane;
    const size_t base = 2 * plane + (size_t)TILE_WIDTH / 32 * 32 * 32 + 2 * 64 * 32 * 4;
    size_t bytes = 0, grouped_at = 0, actual_stride = 0;
    CHECK(fixed_prefill_hmx_vtcm_plan_test(0, 1, &bytes, &grouped_at,
                                            &actual_stride) == 0);
    CHECK(bytes == grouped_at && bytes == base && actual_stride == stride);
    CHECK(fixed_prefill_hmx_vtcm_plan_test(127, 4, &bytes, &grouped_at,
                                            &actual_stride) == 0);
    CHECK((grouped_at & (ACT - 1)) == 0 && actual_stride == stride);
    CHECK(bytes == grouped_at + 3 * stride);
    CHECK(fixed_prefill_hmx_vtcm_plan_test(127, 8, &bytes, &grouped_at,
                                            &actual_stride) == 0);
    CHECK((grouped_at & (ACT - 1)) == 0 && actual_stride == stride);
    CHECK(bytes == grouped_at + 7 * stride);
    CHECK(fixed_prefill_hmx_vtcm_plan_test(SIZE_MAX, 4, &bytes, &grouped_at,
                                            &actual_stride) != 0);
    CHECK(fixed_prefill_hmx_vtcm_plan_test(0, 0, &bytes, &grouped_at,
                                            &actual_stride) != 0);
}
#endif

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
static void test_project_blocks32(void) {
    int8_t *owned[FIXED_PREFILL_OPS];
    const int8_t *weights[FIXED_PREFILL_OPS];
    make_weights(owned);
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) weights[op] = owned[op];
    struct fixed_prefill_hmx *h = NULL;
    CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &h) == 0);
    CHECK(fixed_prefill_hmx_lock(h) == 0);
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        uint16_t *input = aligned_zero((size_t)FIXED_PREFILL_ROWS * widths[op] * sizeof(*input));
        for (size_t i = 0; i < (size_t)FIXED_PREFILL_ROWS * widths[op]; ++i)
            input[i] = (uint16_t)(i * 997u + op * 113u);
        const int32_t *blocks = NULL;
        CHECK(fixed_prefill_hmx_project_blocks(h, op, input, FIXED_PREFILL_ROWS, &blocks) == 0);
        const int64_t *legacy_sum = (const int64_t *)(uintptr_t)0x1234;
        CHECK(fixed_prefill_hmx_project(h, op, input, FIXED_PREFILL_ROWS, &legacy_sum) != 0);
        CHECK(legacy_sum == (const int64_t *)(uintptr_t)0x1234);
        for (int row = 0; row < FIXED_PREFILL_ROWS; ++row)
            for (int col = 0; col < outputs[op]; ++col) {
                const int64_t sum = scalar_dot(owned[op] + (size_t)col * widths[op],
                                                input + (size_t)row * widths[op], widths[op]);
                CHECK(blocks[(size_t)row * outputs[op] + col] == (int32_t)(sum >> 8));
            }
#ifdef FIXED_PREFILL_HMX_PLAN_TEST
        if (op == 0) {
            const int packs = fixed_prefill_hmx_fake_projection_packs();
            const int32_t *shared = NULL;
            CHECK(fixed_prefill_hmx_projection_begin(h) == 0);
            CHECK(fixed_prefill_hmx_project_blocks(h, 0, input, FIXED_PREFILL_ROWS,
                                                    &shared) == 0);
            CHECK(fixed_prefill_hmx_project_blocks(h, 1, input, FIXED_PREFILL_ROWS,
                                                    &shared) == 0);
            CHECK(fixed_prefill_hmx_fake_projection_packs() == packs + 1);
            for (int row = 0; row < FIXED_PREFILL_ROWS; ++row)
                for (int col = 0; col < outputs[1]; ++col) {
                    const int64_t sum = scalar_dot(owned[1] + (size_t)col * widths[1],
                                                    input + (size_t)row * widths[1], widths[1]);
                    CHECK(shared[(size_t)row * outputs[1] + col] == (int32_t)(sum >> 8));
                }
            fixed_prefill_hmx_projection_end(h);
            input[0] ^= 65535u;
            CHECK(fixed_prefill_hmx_project_blocks(h, 0, input, FIXED_PREFILL_ROWS,
                                                    &shared) == 0);
            CHECK(fixed_prefill_hmx_fake_projection_packs() == packs + 2);
            CHECK(fixed_prefill_hmx_projection_begin(h) == 0);
            CHECK(fixed_prefill_hmx_project_blocks(h, 0, input, FIXED_PREFILL_ROWS,
                                                    &shared) == 0);
            CHECK(fixed_prefill_hmx_project_blocks(h, -1, input, FIXED_PREFILL_ROWS,
                                                    &shared) != 0);
            CHECK(fixed_prefill_hmx_projection_begin(h) == 0);
            CHECK(fixed_prefill_hmx_project_blocks(h, 0, input, FIXED_PREFILL_ROWS,
                                                    &shared) == 0);
            CHECK(fixed_prefill_hmx_fake_projection_packs() == packs + 4);
            fixed_prefill_hmx_unlock(h);
            CHECK(fixed_prefill_hmx_lock(h) == 0);
            CHECK(fixed_prefill_hmx_projection_begin(h) == 0);
            CHECK(fixed_prefill_hmx_project_blocks(h, 0, input, FIXED_PREFILL_ROWS,
                                                    &shared) == 0);
            CHECK(fixed_prefill_hmx_fake_projection_packs() == packs + 5);
            fixed_prefill_hmx_projection_end(h);
        }
#endif
        free(input);
    }
    fixed_prefill_hmx_unlock(h);
    fixed_prefill_hmx_destroy(h);
    free_weights(owned);
}
#endif

static int64_t scalar_dot(const int8_t *weight, const uint16_t *input, int width) {
    int64_t value = 0;
    for (int k = 0; k < width; ++k) value += (int64_t)weight[k] * input[k];
    return value;
}

#ifndef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
static int32_t scalar_row_sum(const int8_t *weight, int width) {
    int32_t value = 0;
    for (int k = 0; k < width; ++k) value += weight[k];
    return value;
}

static void test_lifecycle_and_all_ops(void) {
    int8_t *owned[FIXED_PREFILL_OPS];
    const int8_t *weights[FIXED_PREFILL_OPS];
    make_weights(owned);
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) weights[op] = owned[op];
    struct fixed_prefill_hmx *h = NULL;
    fixed_prefill_hmx_fake_reset();
    CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &h) == 0);
    CHECK(h != NULL && fixed_prefill_hmx_fake_live_allocations() > 0);
    CHECK(fixed_prefill_hmx_lock(h) == 0);
    CHECK(fixed_prefill_hmx_lock(h) != 0);
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        uint16_t *input = aligned_zero((size_t)FIXED_PREFILL_ROWS * widths[op] * sizeof(*input));
        for (int row = 0; row < FIXED_PREFILL_ROWS; ++row)
            for (int k = 0; k < widths[op]; ++k)
                input[(size_t)row * widths[op] + k] =
                    (uint16_t)(row * 977u + k * 313u + op * 17u);
        input[0] = 0;
        input[1] = 255;
        input[2] = 256;
        input[(size_t)FIXED_PREFILL_ROWS * widths[op] - 1] = UINT16_MAX;
        const int64_t *sum = NULL;
        CHECK(fixed_prefill_hmx_project(h, op, input, FIXED_PREFILL_ROWS, &sum) == 0);
        CHECK(sum != NULL);
        const int32_t *row_sums = fixed_prefill_hmx_row_sums(h, op);
        CHECK(row_sums != NULL);
        CHECK(fixed_prefill_hmx_width(h, op) == widths[op]);
        CHECK(fixed_prefill_hmx_outputs(h, op) == outputs[op]);
        for (int row = 0; row < FIXED_PREFILL_ROWS; ++row)
            for (int n = 0; n < outputs[op]; ++n) {
                const int64_t want = scalar_dot(owned[op] + (size_t)n * widths[op],
                                                input + (size_t)row * widths[op], widths[op]);
                CHECK(sum[(size_t)row * outputs[op] + n] == want);
            }
        CHECK(fixed_prefill_hmx_project(h, op, input, 1, &sum) == 0);
        for (int n = 0; n < outputs[op]; ++n)
            CHECK(sum[n] == scalar_dot(owned[op] + (size_t)n * widths[op], input, widths[op]));
        for (int n = 0; n < outputs[op]; ++n)
            CHECK(row_sums[n] == scalar_row_sum(owned[op] + (size_t)n * widths[op], widths[op]));
        free(input);
    }
    fixed_prefill_hmx_unlock(h);
    fixed_prefill_hmx_destroy(h);
    CHECK(fixed_prefill_hmx_fake_live_allocations() == 0);
    CHECK(fixed_prefill_hmx_fake_reverse_cleanup_ok());
    free_weights(owned);
}
#endif

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
static void test_direct_project_codes(void) {
    int8_t *owned[FIXED_PREFILL_OPS];
    const int8_t *weights[FIXED_PREFILL_OPS];
    make_weights(owned);
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) weights[op] = owned[op];
    struct fixed_prefill_hmx *h = NULL;
    CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &h) == 0);
    CHECK(fixed_prefill_hmx_lock(h) == 0);
    const struct fixed_encoding in = {0.0001, -2000};
    const struct fixed_encoding out = {0.0001, -100};
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        const size_t count = (size_t)FIXED_PREFILL_ROWS * outputs[op];
        uint16_t *input = aligned_zero((size_t)FIXED_PREFILL_ROWS * widths[op] * sizeof(*input));
        uint16_t *actual = aligned_zero(count * sizeof(*actual));
        uint16_t *expected = aligned_zero(count * sizeof(*expected));
        uint16_t *stage = aligned_zero(count * sizeof(*stage));
        float *scales = aligned_zero((size_t)outputs[op] * sizeof(*scales));
        struct fixed_prefill_project_channel *channels =
            aligned_zero((size_t)outputs[op] * sizeof(*channels));
        CHECK(input && actual && expected && stage && scales && channels);
        for (size_t i = 0; i < (size_t)FIXED_PREFILL_ROWS * widths[op]; ++i)
            input[i] = (uint16_t)(i * 997u + op * 113u);
        input[0] = 0;
        input[1] = 255;
        input[2] = 256;
        input[(size_t)FIXED_PREFILL_ROWS * widths[op] - 1] = UINT16_MAX;
        for (int col = 0; col < outputs[op]; ++col) scales[col] = 0.25f + (float)(col % 7) / 32.0f;
        CHECK(fixed_prefill_project_prepare(fixed_prefill_hmx_row_sums(h, op), scales,
                                            outputs[op], in, out, channels) == 0);
        const int64_t *sums = NULL;
        CHECK(fixed_prefill_hmx_project(h, op, input, FIXED_PREFILL_ROWS, &sums) == 0);
        CHECK(fixed_prefill_project_prepared(sums, FIXED_PREFILL_ROWS, outputs[op], out,
                                             channels, stage, count, expected) == 0);
        CHECK(fixed_prefill_hmx_project_codes(h, op, input, FIXED_PREFILL_ROWS,
                                              channels, out, actual) == 0);
        CHECK(!memcmp(actual, expected, count * sizeof(*actual)));
        memset(actual, 0xa5, count * sizeof(*actual));
        const double saved = channels[outputs[op] - 1].multiplier;
        channels[outputs[op] - 1].multiplier = NAN;
        CHECK(fixed_prefill_hmx_project_codes(h, op, input, FIXED_PREFILL_ROWS,
                                              channels, out, actual) != 0);
        for (size_t i = 0; i < count; ++i) CHECK(actual[i] == 0xa5a5);
        channels[outputs[op] - 1].multiplier = saved;
        free(channels);
        free(scales);
        free(stage);
        free(expected);
        free(actual);
        free(input);
    }
    fixed_prefill_hmx_unlock(h);
    fixed_prefill_hmx_destroy(h);
    free_weights(owned);
}
#endif

static void test_rejects_bad_calls_without_publishing(void) {
    int8_t *owned[FIXED_PREFILL_OPS];
    const int8_t *weights[FIXED_PREFILL_OPS];
    make_weights(owned);
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) weights[op] = owned[op];
    struct fixed_prefill_hmx *h = NULL;
    uint16_t *raw = aligned_zero((size_t)FIXED_PREFILL_ROWS * widths[0] * sizeof(*raw) + ALIGN);
    uint16_t *input = (uint16_t *)(((uintptr_t)raw + ALIGN - 1) & ~(uintptr_t)(ALIGN - 1));
    const int64_t *sum = (const int64_t *)(uintptr_t)0x1234;
    CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &h) == 0);
    CHECK(fixed_prefill_hmx_project(h, 0, input, FIXED_PREFILL_ROWS, &sum) != 0 && sum == (void *)0x1234);
    CHECK(fixed_prefill_hmx_lock(h) == 0);
    CHECK(fixed_prefill_hmx_project(h, -1, input, FIXED_PREFILL_ROWS, &sum) != 0 && sum == (void *)0x1234);
    CHECK(fixed_prefill_hmx_project(h, FIXED_PREFILL_OPS, input, FIXED_PREFILL_ROWS, &sum) != 0 && sum == (void *)0x1234);
    CHECK(fixed_prefill_hmx_project(h, 0, input, 0, &sum) != 0 && sum == (void *)0x1234);
    CHECK(fixed_prefill_hmx_project(h, 0, input, FIXED_PREFILL_ROWS + 1, &sum) != 0 && sum == (void *)0x1234);
    CHECK(fixed_prefill_hmx_project(h, 0, input + 1, FIXED_PREFILL_ROWS, &sum) != 0 && sum == (void *)0x1234);
    CHECK(fixed_prefill_hmx_project(h, 0, input, FIXED_PREFILL_ROWS, NULL) != 0);
    CHECK(fixed_prefill_hmx_project(NULL, 0, input, FIXED_PREFILL_ROWS, &sum) != 0 && sum == (void *)0x1234);
    CHECK(fixed_prefill_hmx_row_sums(h, -1) == NULL);
    CHECK(fixed_prefill_hmx_width(h, FIXED_PREFILL_OPS) == 0);
    CHECK(fixed_prefill_hmx_outputs(NULL, 0) == 0);
    fixed_prefill_hmx_unlock(h);
    fixed_prefill_hmx_unlock(h);
    fixed_prefill_hmx_destroy(h);
    free(raw);

    int bad_widths[FIXED_PREFILL_OPS];
    memcpy(bad_widths, widths, sizeof bad_widths);
    bad_widths[0] = 768;
    h = (struct fixed_prefill_hmx *)(uintptr_t)0x1234;
    CHECK(fixed_prefill_hmx_create(weights, bad_widths, outputs, FIXED_PREFILL_OPS, &h) != 0);
    CHECK(h == (void *)0x1234);
    CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS - 1, &h) != 0);
    CHECK(h == (void *)0x1234);
    CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, NULL) != 0);
    const int8_t *bad_weights[FIXED_PREFILL_OPS];
    memcpy(bad_weights, weights, sizeof bad_weights);
    bad_weights[3] = NULL;
    CHECK(fixed_prefill_hmx_create(bad_weights, widths, outputs, FIXED_PREFILL_OPS, &h) != 0);
    CHECK(h == (void *)0x1234);
    free_weights(owned);
}

static void test_create_failure_cleans_in_reverse(void) {
    int8_t *owned[FIXED_PREFILL_OPS];
    const int8_t *weights[FIXED_PREFILL_OPS];
    make_weights(owned);
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) weights[op] = owned[op];
    for (int fail = 0; fail < 30; ++fail) {
        struct fixed_prefill_hmx *h = (struct fixed_prefill_hmx *)(uintptr_t)0x1234;
        fixed_prefill_hmx_fake_reset();
        fixed_prefill_hmx_fake_fail_after(fail);
        CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &h) != 0);
        CHECK(h == (void *)0x1234);
        CHECK(fixed_prefill_hmx_fake_live_allocations() == 0);
        CHECK(fixed_prefill_hmx_fake_reverse_cleanup_ok());
    }
    fixed_prefill_hmx_fake_reset();
    struct fixed_prefill_hmx *h = NULL;
    CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &h) == 0);
    fixed_prefill_hmx_destroy(h);
    CHECK(fixed_prefill_hmx_fake_live_allocations() == 0);
    CHECK(fixed_prefill_hmx_fake_reverse_cleanup_ok());
    free_weights(owned);
}

static void test_real_shapes_only(void) {
    int8_t *owned[FIXED_PREFILL_OPS];
    const int8_t *weights[FIXED_PREFILL_OPS];
    make_weights(owned);
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) weights[op] = owned[op];
    fixed_prefill_hmx_fake_reset();
    struct fixed_prefill_hmx *h = NULL;
    CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &h) == 0);
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        CHECK(fixed_prefill_hmx_width(h, op) == widths[op]);
        CHECK(fixed_prefill_hmx_outputs(h, op) == outputs[op]);
    }
    fixed_prefill_hmx_destroy(h);
    CHECK(fixed_prefill_hmx_fake_live_allocations() == 0);
    CHECK(fixed_prefill_hmx_fake_reverse_cleanup_ok());

    int bad_outputs[FIXED_PREFILL_OPS];
    memcpy(bad_outputs, outputs, sizeof bad_outputs);
    bad_outputs[FIXED_PREFILL_DOWN] += 32;
    h = (struct fixed_prefill_hmx *)(uintptr_t)0x1234;
    CHECK(fixed_prefill_hmx_create(weights, widths, bad_outputs, FIXED_PREFILL_OPS, &h) != 0);
    CHECK(h == (void *)0x1234);
    free_weights(owned);
}

static void test_swiglu_exact_and_failure_atomic(const char *fixture) {
    enum { COUNT = 4096, TAIL_COUNT = 4093 };
    uint16_t *table = aligned_zero(65536 * sizeof(*table));
    uint16_t *gate = aligned_zero(COUNT * sizeof(*gate));
    uint16_t *up = aligned_zero(COUNT * sizeof(*up));
    uint16_t *scalar = aligned_zero(COUNT * sizeof(*scalar));
    uint16_t *hvx = aligned_zero(COUNT * sizeof(*hvx));
    uint16_t *expected = aligned_zero(COUNT * sizeof(*expected));
    const struct fixed_encoding silu = {0.00010621885303407907, -2622};
    const struct fixed_encoding up_encoding = {0.00014188297791406512, -30356};
    const struct fixed_encoding out = {0.00019785032782237977, -34305};
    const struct fixed_encoding gate_encoding = {0.00023143597354646772, -36625};
    const struct fixed_encoding sigmoid = {1.52587890625e-05, 0};
    CHECK(fixed_prefill_silu_table(gate_encoding, sigmoid, silu, table, 65536) == 0);
    read_exact(fixture, "swiglu_gate.u16", gate, COUNT * sizeof(*gate));
    read_exact(fixture, "swiglu_up.u16", up, COUNT * sizeof(*up));
    read_exact(fixture, "swiglu_product.u16", expected, COUNT * sizeof(*expected));
    CHECK(fixed_prefill_swiglu_codes(gate, up, COUNT, table, silu, up_encoding, out, scalar) == 0);
    CHECK(!memcmp(expected, scalar, COUNT * sizeof(*expected)));
    memset(hvx, 0x5a, COUNT * sizeof(*hvx));
    CHECK(fixed_prefill_swiglu_hvx(gate, up, COUNT, table, silu, up_encoding, out, hvx) == 0);
    CHECK(!memcmp(expected, hvx, COUNT * sizeof(*expected)));
    memset(hvx, 0x5a, COUNT * sizeof(*hvx));
    CHECK(fixed_prefill_swiglu_hvx(gate, up, TAIL_COUNT, table, silu, up_encoding, out, hvx) == 0);
    CHECK(!memcmp(expected, hvx, TAIL_COUNT * sizeof(*expected)));
    for (size_t i = TAIL_COUNT; i < COUNT; ++i) CHECK(hvx[i] == 0x5a5a);
#ifdef __hexagon__
    const uint16_t *bad_gate = (const uint16_t *)((const uint8_t *)gate + sizeof(uint16_t));
    const uint16_t *bad_up = (const uint16_t *)((const uint8_t *)up + sizeof(uint16_t));
    const uint16_t *bad_table = (const uint16_t *)((const uint8_t *)table + sizeof(uint16_t));
    uint16_t *bad_product = (uint16_t *)((uint8_t *)hvx + sizeof(uint16_t));
    memset(hvx, 0x5a, COUNT * sizeof(*hvx));
    CHECK(fixed_prefill_swiglu_hvx(bad_gate, up, COUNT - 1, table, silu, up_encoding, out, hvx) != 0);
    CHECK(fixed_prefill_swiglu_hvx(gate, bad_up, COUNT - 1, table, silu, up_encoding, out, hvx) != 0);
    CHECK(fixed_prefill_swiglu_hvx(gate, up, COUNT, bad_table, silu, up_encoding, out, hvx) != 0);
    CHECK(fixed_prefill_swiglu_hvx(gate, up, COUNT - 1, table, silu, up_encoding, out, bad_product) != 0);
    for (size_t i = 0; i < COUNT; ++i) CHECK(hvx[i] == 0x5a5a);
#endif
    memset(hvx, 0x5a, COUNT * sizeof(*hvx));
    CHECK(fixed_prefill_swiglu_hvx(NULL, up, COUNT, table, silu, up_encoding, out, hvx) != 0);
    CHECK(fixed_prefill_swiglu_hvx(gate, up, 0, table, silu, up_encoding, out, hvx) != 0);
    CHECK(fixed_prefill_swiglu_hvx(gate, up, SIZE_MAX, table, silu, up_encoding, out, hvx) != 0);
    CHECK(fixed_prefill_swiglu_hvx(gate, up, COUNT, table, (struct fixed_encoding){0.0, -2622},
                                    up_encoding, out, hvx) != 0);
    for (size_t i = 0; i < COUNT; ++i) CHECK(hvx[i] == 0x5a5a);
    free(expected);
    free(hvx);
    free(scalar);
    free(up);
    free(gate);
    free(table);
}

#ifdef DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
static uint16_t av_code_oracle(int64_t blocks, double multiplier, struct fixed_encoding out) {
    const double value = (double)(blocks * 256) * multiplier;
    const double code = floor(floor(value * 256.0 + 0.5) / 256.0 + 0.5) - out.offset;
    return (uint16_t)(code < 0 ? 0 : code > UINT16_MAX ? UINT16_MAX : code);
}

static void test_av_block_lut(void) {
    uint16_t *table = aligned_zero(FIXED_PREFILL_AV_LUT_CODES * sizeof(*table));
    const struct fixed_encoding out = {1.0, -8192};
    const double multiplier = 0.375;
    CHECK(fixed_prefill_av_lut_build(multiplier, out, table, FIXED_PREFILL_AV_LUT_CODES) == 0);
    for (int64_t block = -FIXED_PREFILL_AV_LUT_HALF; block < FIXED_PREFILL_AV_LUT_HALF; ++block) {
        uint16_t actual = 0;
        CHECK(fixed_prefill_av_lut_code(table, block, multiplier, out, &actual) == 1);
        CHECK(actual == av_code_oracle(block, multiplier, out));
    }
    const int64_t outside[] = {
        INT32_MIN, -FIXED_PREFILL_AV_LUT_HALF - 1, FIXED_PREFILL_AV_LUT_HALF, INT32_MAX,
        INT64_MIN / 256, INT64_MAX / 256,
    };
    for (size_t i = 0; i < sizeof(outside) / sizeof(outside[0]); ++i) {
        uint16_t actual = 0;
        CHECK(fixed_prefill_av_lut_code(table, outside[i], multiplier, out, &actual) == 0);
        CHECK(actual == av_code_oracle(outside[i], multiplier, out));
    }
    uint16_t actual = 0;
    CHECK(fixed_prefill_av_lut_code(table, INT64_MIN, multiplier, out, &actual) < 0);
    CHECK(fixed_prefill_av_lut_code(table, INT64_MAX, multiplier, out, &actual) < 0);
    CHECK(fixed_prefill_av_lut_build(0.0, out, table, FIXED_PREFILL_AV_LUT_CODES) != 0);
    CHECK(fixed_prefill_av_lut_build(NAN, out, table, FIXED_PREFILL_AV_LUT_CODES) != 0);
    CHECK(fixed_prefill_av_lut_build(multiplier, out, table, FIXED_PREFILL_AV_LUT_CODES - 1) != 0);
    free(table);
}
#endif

int main(int argc, char **argv) {
    CHECK(argc == 2);
#ifdef DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
    test_av_block_lut();
    if (!strcmp(argv[1], "av-lut-only")) {
        puts("FIXED_PREFILL_AV_LUT PASS");
        return 0;
    }
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
    test_direct_project_codes();
#endif
    if (!strcmp(argv[1], "shape-only")) {
        test_real_shapes_only();
        puts("FIXED_PREFILL_HMX_SHAPES PASS");
        return 0;
    }
#ifndef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    test_lifecycle_and_all_ops();
#endif
    test_rejects_bad_calls_without_publishing();
#ifdef FIXED_PREFILL_HMX_PLAN_TEST
    test_vtcm_plan();
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    test_project_blocks32();
#endif
    test_create_failure_cleans_in_reverse();
    test_swiglu_exact_and_failure_atomic(argv[1]);
    puts("FIXED_PREFILL_HMX_UNIT PASS");
    return 0;
}
