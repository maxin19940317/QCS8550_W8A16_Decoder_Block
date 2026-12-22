#include "fixed_prefill_hmx.h"
#include "fixed_project.h"
#include "decoder_block.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static const int widths[FIXED_PREFILL_OPS] = {896, 896, 896, 896, 896, 896, 4864};
static const int outputs[FIXED_PREFILL_OPS] = {896, 128, 128, 896, 4864, 4864, 896};

static void *aligned_zero(size_t bytes) {
    void *p = NULL;
    CHECK(posix_memalign(&p, 128, bytes) == 0);
    memset(p, 0, bytes);
    return p;
}

int main(void) {
    struct fixed_projection weights[FIXED_PREFILL_OPS] = {0};
    double *multipliers[FIXED_PREFILL_OPS] = {0};
    uint16_t *input = NULL, *expected = NULL, *actual = NULL;
    struct fixed_projector *projector = NULL;
    const struct fixed_encoding in = {0.0007, -32768};
    const struct fixed_encoding out = {0.0011, -19000};
    int status = 1;

    input = aligned_zero((size_t)4864 * sizeof(*input));
    expected = aligned_zero((size_t)4864 * sizeof(*expected));
    actual = aligned_zero((size_t)4864 * sizeof(*actual));
    for (size_t k = 0; k < 4864; ++k)
        input[k] = (uint16_t)(k * 997u + 251u);
    input[0] = 0;
    input[1] = 255;
    input[2] = 256;
    input[3] = UINT16_MAX;

    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        const size_t count = (size_t)widths[op] * outputs[op];
        weights[op].codes = aligned_zero(count);
        weights[op].scales = aligned_zero((size_t)outputs[op] * sizeof(*weights[op].scales));
        weights[op].row_sums = aligned_zero((size_t)outputs[op] * sizeof(*weights[op].row_sums));
        multipliers[op] = aligned_zero((size_t)outputs[op] * sizeof(*multipliers[op]));
        weights[op].multipliers = multipliers[op];
        weights[op].width = (size_t)widths[op];
        weights[op].rows = (size_t)outputs[op];
        for (int n = 0; n < outputs[op]; ++n) {
            int8_t *row = weights[op].codes + (size_t)n * widths[op];
            row[0] = (int8_t)(-128 + (op * 17 + n) % 256);
            row[widths[op] - 1] = (int8_t)(127 - (op * 13 + n) % 256);
            weights[op].row_sums[n] = (int32_t)row[0] + row[widths[op] - 1];
            weights[op].scales[n] = 0.0003f + (float)(op + n % 11) * 0.000001f;
        }
        fixed_project_build_multiplier_cache(weights[op].scales, weights[op].rows, in.scale, out.scale,
                                             multipliers[op]);
    }

    fixed_prefill_hmx_fake_reset();
    CHECK(fixed_projector_create(&projector) == DECODER_BLOCK_OK);
    CHECK(fixed_projector_enable_hmx(projector, weights) == DECODER_BLOCK_OK);
    const int unready_op = 0;
    for (int n = 0; n < outputs[unready_op]; ++n) actual[n] = UINT16_C(0xa55a);
    CHECK(fixed_project(projector, &weights[unready_op], input, in, out, actual) == DECODER_BLOCK_RESOURCE);
    for (int n = 0; n < outputs[unready_op]; ++n) CHECK(actual[n] == UINT16_C(0xa55a));
    CHECK(fixed_projector_hmx_lock(projector) == DECODER_BLOCK_OK);
    CHECK(fixed_projector_hmx_lock(projector) == DECODER_BLOCK_RESOURCE);
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        const struct fixed_projection copied_weight = weights[op];
        fixed_matmul(weights[op].codes, weights[op].scales, weights[op].rows,
                     weights[op].width, input, in, out, expected);
        CHECK(fixed_project(projector, &copied_weight, input, in, out, actual) == DECODER_BLOCK_OK);
        CHECK(memcmp(expected, actual, weights[op].rows * sizeof(*actual)) == 0);
    }
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op)
        CHECK(fixed_prefill_hmx_fake_project_calls(op) == 1);
    fixed_projector_hmx_unlock(projector);
    fixed_projector_destroy(projector);
    projector = NULL;
    CHECK(fixed_prefill_hmx_fake_live_allocations() == 0);
    CHECK(fixed_prefill_hmx_fake_reverse_cleanup_ok());
    status = 0;

    if (projector) fixed_projector_destroy(projector);
    for (int op = FIXED_PREFILL_OPS - 1; op >= 0; --op) {
        free(weights[op].row_sums);
        free(multipliers[op]);
        free(weights[op].scales);
        free(weights[op].codes);
    }
    free(actual);
    free(expected);
    free(input);
    if (!status) puts("FIXED_DECODE_HMX PASS");
    return status;
}
