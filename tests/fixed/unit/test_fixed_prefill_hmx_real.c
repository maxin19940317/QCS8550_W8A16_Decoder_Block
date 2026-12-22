#include "fixed_prefill_hmx.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum { ALIGN = 128, WIDTH = 128, OUTPUTS = 32 };

static void *aligned_zero(size_t bytes) {
    void *p = memalign(ALIGN, bytes);
    CHECK(p != NULL);
    memset(p, 0, bytes);
    return p;
}

static int64_t scalar_dot(const int8_t *weight, const uint16_t *input) {
    int64_t result = 0;
    for (int k = 0; k < WIDTH; ++k) result += (int64_t)weight[k] * input[k];
    return result;
}

int main(void) {
    int widths[FIXED_PREFILL_OPS], outputs[FIXED_PREFILL_OPS];
    int8_t *owned[FIXED_PREFILL_OPS];
    const int8_t *weights[FIXED_PREFILL_OPS];
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        widths[op] = WIDTH;
        outputs[op] = OUTPUTS;
        owned[op] = aligned_zero((size_t)WIDTH * OUTPUTS);
        weights[op] = owned[op];
        for (int n = 0; n < OUTPUTS; ++n)
            for (int k = 0; k < WIDTH; ++k)
                owned[op][(size_t)n * WIDTH + k] =
                    (int8_t)(((op * 29 + n * 13 + k * 7) % 255) - 127);
        owned[op][0] = INT8_MIN;
        owned[op][(size_t)WIDTH * OUTPUTS - 1] = INT8_MAX;
    }

    struct fixed_prefill_hmx *h = NULL;
    CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &h) == 0);
    CHECK(h != NULL);
    CHECK(fixed_prefill_hmx_lock(h) == 0);
    CHECK(fixed_prefill_hmx_lock(h) != 0);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    uint16_t *input = aligned_zero((size_t)FIXED_PREFILL_FFN_ROWS * WIDTH * sizeof(*input));
    for (size_t i = 0; i < (size_t)FIXED_PREFILL_FFN_ROWS * WIDTH; ++i)
        input[i] = (uint16_t)(i * 997u);
    const int32_t *blocks = NULL;
    const int64_t *legacy_sum = (const int64_t *)(uintptr_t)0x1234;
    CHECK(fixed_prefill_hmx_project(h, FIXED_PREFILL_Q, input, FIXED_PREFILL_ROWS, &legacy_sum) != 0);
    CHECK(legacy_sum == (const int64_t *)(uintptr_t)0x1234);
    CHECK(fixed_prefill_hmx_projection_begin(h) == 0);
    for (int op = FIXED_PREFILL_Q; op <= FIXED_PREFILL_V; ++op) {
        CHECK(fixed_prefill_hmx_project_blocks(h, op, input, FIXED_PREFILL_ROWS, &blocks) == 0);
        for (int row = 0; row < FIXED_PREFILL_ROWS; ++row)
            for (int n = 0; n < OUTPUTS; ++n)
                CHECK(blocks[(size_t)row * OUTPUTS + n] ==
                      (int32_t)(scalar_dot(owned[op] + (size_t)n * WIDTH,
                                           input + (size_t)row * WIDTH) >> 8));
    }
    fixed_prefill_hmx_projection_end(h);
    for (size_t i = 0; i < (size_t)FIXED_PREFILL_ROWS * WIDTH; ++i) input[i] ^= 65535u;
    CHECK(fixed_prefill_hmx_project_blocks(h, FIXED_PREFILL_Q, input, FIXED_PREFILL_ROWS, &blocks) == 0);
    for (int row = 0; row < FIXED_PREFILL_ROWS; ++row)
        for (int n = 0; n < OUTPUTS; ++n)
            CHECK(blocks[(size_t)row * OUTPUTS + n] ==
                  (int32_t)(scalar_dot(owned[FIXED_PREFILL_Q] + (size_t)n * WIDTH,
                                       input + (size_t)row * WIDTH) >> 8));
    CHECK(fixed_prefill_hmx_projection_begin(h) == 0);
    CHECK(fixed_prefill_hmx_project_blocks(h, FIXED_PREFILL_Q, input, FIXED_PREFILL_ROWS, &blocks) == 0);
    CHECK(fixed_prefill_hmx_project_blocks(h, -1, input, FIXED_PREFILL_ROWS, &blocks) != 0);
    for (size_t i = 0; i < (size_t)FIXED_PREFILL_ROWS * WIDTH; ++i) input[i] ^= 65535u;
    CHECK(fixed_prefill_hmx_projection_begin(h) == 0);
    CHECK(fixed_prefill_hmx_project_blocks(h, FIXED_PREFILL_Q, input, FIXED_PREFILL_ROWS, &blocks) == 0);
    for (int row = 0; row < FIXED_PREFILL_ROWS; ++row)
        for (int n = 0; n < OUTPUTS; ++n)
            CHECK(blocks[(size_t)row * OUTPUTS + n] ==
                  (int32_t)(scalar_dot(owned[FIXED_PREFILL_Q] + (size_t)n * WIDTH,
                                       input + (size_t)row * WIDTH) >> 8));
    fixed_prefill_hmx_unlock(h);
    CHECK(fixed_prefill_hmx_lock(h) == 0);
    CHECK(fixed_prefill_hmx_projection_begin(h) == 0);
    fixed_prefill_hmx_projection_end(h);
#if defined(DECODER_BLOCK_FIXED_T512_FFN_GROUP)
    CHECK(fixed_prefill_hmx_projection_begin(h) == 0);
    for (int op = FIXED_PREFILL_GATE; op <= FIXED_PREFILL_UP; ++op) {
        CHECK(fixed_prefill_hmx_project_blocks(h, op, input, FIXED_PREFILL_FFN_ROWS, &blocks) == 0);
        for (int row = 0; row < FIXED_PREFILL_FFN_ROWS; ++row)
            for (int n = 0; n < OUTPUTS; ++n)
                CHECK(blocks[(size_t)row * OUTPUTS + n] ==
                      (int32_t)(scalar_dot(owned[op] + (size_t)n * WIDTH,
                                           input + (size_t)row * WIDTH) >> 8));
    }
    fixed_prefill_hmx_projection_end(h);
#endif
    free(input);
#else
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        uint16_t *input = aligned_zero((size_t)FIXED_PREFILL_ROWS * WIDTH * sizeof(*input));
        for (int row = 0; row < FIXED_PREFILL_ROWS; ++row)
            for (int k = 0; k < WIDTH; ++k)
                input[(size_t)row * WIDTH + k] =
                    (uint16_t)(row * 977u + k * 313u + op * 17u);
        input[0] = 0;
        input[1] = 255;
        input[2] = 256;
        input[(size_t)FIXED_PREFILL_ROWS * WIDTH - 1] = UINT16_MAX;
        const int64_t *sum = NULL;
        CHECK(fixed_prefill_hmx_project(h, op, input, FIXED_PREFILL_ROWS, &sum) == 0);
        CHECK(sum != NULL);
        for (int row = 0; row < FIXED_PREFILL_ROWS; ++row)
            for (int n = 0; n < OUTPUTS; ++n)
                CHECK(sum[(size_t)row * OUTPUTS + n] ==
                      scalar_dot(owned[op] + (size_t)n * WIDTH, input + (size_t)row * WIDTH));
        CHECK(fixed_prefill_hmx_project(h, op, input, 1, &sum) == 0);
        for (int n = 0; n < OUTPUTS; ++n)
            CHECK(sum[n] == scalar_dot(owned[op] + (size_t)n * WIDTH, input));
        free(input);
    }
#endif
    fixed_prefill_hmx_unlock(h);
    fixed_prefill_hmx_destroy(h);
    for (int op = FIXED_PREFILL_OPS - 1; op >= 0; --op) free(owned[op]);
    puts("FIXED_PREFILL_HMX_REAL PASS");
    return 0;
}
