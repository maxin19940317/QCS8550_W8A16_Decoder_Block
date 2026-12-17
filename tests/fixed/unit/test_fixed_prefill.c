#include "decoder_block.h"
#include "fixed_prefill.h"
#include "fixed_prefill_kernels.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum { HIDDEN = 896, KV = 128, FFN = 4864, ROWS = 512, TILE = 64 };

static struct fixed_projection projection[FIXED_PREFILL_OPS];
static int8_t weight_byte[FIXED_PREFILL_OPS];
static double gamma1[HIDDEN], gamma2[HIDDEN], bias1[HIDDEN], bias2[HIDDEN];
static float projection_scale[FFN], sign[64];
static int32_t projection_sum[FFN];
static uint16_t q_bias[HIDDEN], k_bias[KV], v_bias[KV], cos_codes[513 * 64], sin_codes[513 * 64];

static struct fixed_encoding encoding(void) {
    const struct fixed_encoding result = {1.0 / 65536.0, -32768};
    return result;
}

static void fixture(struct fixed_prefill_config *config) {
    memset(config, 0, sizeof(*config));
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        projection[op].codes = &weight_byte[op];
        projection[op].scales = projection_scale;
        projection[op].row_sums = projection_sum;
        projection[op].rows = op == FIXED_PREFILL_K || op == FIXED_PREFILL_V ? KV :
                              op == FIXED_PREFILL_GATE || op == FIXED_PREFILL_UP ? FFN : HIDDEN;
        projection[op].width = op == FIXED_PREFILL_DOWN ? FFN : HIDDEN;
    }
    for (int i = 0; i < FIXED_PREFILL_TENSOR_COUNT; ++i) config->tensor[i] = encoding();
    config->weights = projection;
    config->gamma1 = gamma1; config->gamma2 = gamma2;
    config->bias1 = bias1; config->bias2 = bias2; config->rope_sign = sign;
    config->q_bias = q_bias; config->k_bias = k_bias; config->v_bias = v_bias;
    config->cos = cos_codes; config->sin = sin_codes;
    config->q_bias_encoding = encoding(); config->k_bias_encoding = encoding();
    config->v_bias_encoding = encoding(); config->k8 = encoding(); config->v8 = encoding();
    config->attention_scale_code = 32768;
    config->epsilon = 1e-5;
}

static void test_create_failure_cleans_in_reverse(void) {
    struct fixed_prefill_config config;
    fixture(&config);
    for (int fail = 1; fail <= FIXED_PREFILL_CREATE_STEPS; ++fail) {
        struct fixed_prefill *prefill = (struct fixed_prefill *)(uintptr_t)1;
        fixed_prefill_test_reset();
        fixed_prefill_fail_allocation_at(fail);
        CHECK(fixed_prefill_create(&config, &prefill) == DECODER_BLOCK_RESOURCE);
        CHECK(prefill == NULL);
        CHECK(fixed_prefill_live_allocations() == 0);
        CHECK(fixed_prefill_reverse_cleanup_ok());
    }
    fixed_prefill_test_reset();
}

static void test_rope_rejects_in_place_output(void) {
    uint16_t codes[64], cos_codes[64], sin_codes[64];
    float rope_sign[64];
    for (int i = 0; i < 64; ++i) {
        codes[i] = (uint16_t)(30000 + i);
        cos_codes[i] = 32768;
        sin_codes[i] = 32768;
        rope_sign[i] = i < 32 ? -1.0f : 1.0f;
    }
    uint16_t before[64];
    memcpy(before, codes, sizeof(codes));
    const struct fixed_encoding e = encoding();
    const struct fixed_rope_encodings rope = {e, e, e, e, e, e, e, e, FIXED_ROPE_ROW_MAJOR};
    CHECK(fixed_prefill_rope_rows(codes, 1, 1, cos_codes, sin_codes, rope_sign, &rope, codes) != 0);
    CHECK(!memcmp(codes, before, sizeof(codes)));
}

static void test_order_and_first_error_are_atomic(void) {
    struct fixed_prefill_config config;
    fixture(&config);
    struct fixed_prefill *prefill = NULL;
    CHECK(fixed_prefill_create(&config, &prefill) == DECODER_BLOCK_OK);
    float *hidden = calloc((size_t)ROWS * HIDDEN, sizeof(*hidden));
    uint16_t *out = malloc((size_t)ROWS * HIDDEN * sizeof(*out));
    uint16_t *key = malloc((size_t)ROWS * KV * sizeof(*key));
    uint16_t *value = malloc((size_t)ROWS * KV * sizeof(*value));
    CHECK(hidden && out && key && value);

    for (int stage = 0; stage < FIXED_PREFILL_STAGE_COUNT; ++stage) {
        memset(out, 0x5a, (size_t)ROWS * HIDDEN * sizeof(*out));
        memset(key, 0x5a, (size_t)ROWS * KV * sizeof(*key));
        memset(value, 0x5a, (size_t)ROWS * KV * sizeof(*value));
        fixed_prefill_test_fail_stage(3, stage);
        CHECK(fixed_prefill_run(prefill, hidden, out, key, value) == DECODER_BLOCK_RESOURCE);
        CHECK(fixed_prefill_test_trace_count() == (size_t)(3 * FIXED_PREFILL_STAGE_COUNT + stage + 1));
        for (size_t i = 0; i < (size_t)ROWS * HIDDEN; ++i) CHECK(out[i] == 0x5a5a);
        for (size_t i = 0; i < (size_t)ROWS * KV; ++i) CHECK(key[i] == 0x5a5a && value[i] == 0x5a5a);
    }

    fixed_prefill_test_fail_stage(-1, -1);
    CHECK(fixed_prefill_run(prefill, hidden, out, key, value) == DECODER_BLOCK_OK);
    CHECK(fixed_prefill_test_trace_count() == 8u * FIXED_PREFILL_STAGE_COUNT);
    for (size_t tile = 0; tile < 8; ++tile)
        for (int stage = 0; stage < FIXED_PREFILL_STAGE_COUNT; ++stage) {
            size_t at = tile * FIXED_PREFILL_STAGE_COUNT + (size_t)stage;
            CHECK(fixed_prefill_test_trace_tile(at) == (int)tile);
            CHECK(fixed_prefill_test_trace_stage(at) == stage);
        }

    free(value); free(key); free(out); free(hidden);
    fixed_prefill_destroy(prefill);
    CHECK(fixed_prefill_live_allocations() == 0);
    CHECK(fixed_prefill_reverse_cleanup_ok());
}

#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
static void test_input_encode_parts(void) {
    struct fixed_projector *pool = NULL;
    CHECK(fixed_projector_create(&pool) == DECODER_BLOCK_OK);
    float input[107] __attribute__((aligned(128)));
    uint16_t expected[105], actual[105], original[105];
    const struct fixed_encoding format = {0.03349481150507927, -3852};
    for (size_t i = 0; i < 107; ++i) input[i] = (float)(i * 31) - 273.25f;
    const size_t indexes[] = {0, 31, 32, 63, 64, 104};
    const float rejected[] = {NAN, INFINITY, -INFINITY};
    CHECK(fixed_encode_host_input(input + 1, 105, format, expected) == 0);
    CHECK(fixed_prefill_encode_parallel(pool, input + 1, 5, 21, format, actual) == 0);
    CHECK(!memcmp(expected, actual, sizeof actual));
    memset(original, 0x5a, sizeof original);
    for (size_t i = 0; i < sizeof indexes / sizeof indexes[0]; ++i) {
        const size_t at = indexes[i] + 1;
        const float saved = input[at];
        for (size_t j = 0; j < sizeof rejected / sizeof rejected[0]; ++j) {
            input[at] = rejected[j];
            memcpy(actual, original, sizeof actual);
            CHECK(fixed_prefill_encode_parallel(pool, input + 1, 5, 21, format, actual) != 0);
            CHECK(!memcmp(actual, original, sizeof actual));
        }
        input[at] = saved;
    }
    CHECK(fixed_prefill_encode_parallel(pool, input + 1, 5, 21, format, actual) == 0);
    CHECK(!memcmp(expected, actual, sizeof actual));
    fixed_projector_destroy(pool);
}
#endif

int main(void) {
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
    test_input_encode_parts();
#endif
    test_rope_rejects_in_place_output();
    test_create_failure_cleans_in_reverse();
    test_order_and_first_error_are_atomic();
    puts("FIXED_PREFILL_UNIT PASS");
    return 0;
}
