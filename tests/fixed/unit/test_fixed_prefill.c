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
    for (size_t i = 0; i < FFN; ++i) projection_scale[i] = 1.0f;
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

static void test_rope_in_place_output(void) {
    uint16_t codes[64], expected[64], cos_codes[64], sin_codes[64];
    float rope_sign[64];
    for (int i = 0; i < 64; ++i) {
        codes[i] = (uint16_t)(30000 + i);
        cos_codes[i] = 32768;
        sin_codes[i] = 32768;
        rope_sign[i] = i < 32 ? -1.0f : 1.0f;
    }
    const struct fixed_encoding e = encoding();
    const struct fixed_rope_encodings rope = {e, e, e, e, e, e, e, e, FIXED_ROPE_ROW_MAJOR};
    CHECK(fixed_prefill_rope_rows(codes, 1, 1, cos_codes, sin_codes, rope_sign, &rope, expected) == 0);
    CHECK(fixed_prefill_rope_rows(codes, 1, 1, cos_codes, sin_codes, rope_sign, &rope, codes) == 0);
    CHECK(!memcmp(codes, expected, sizeof(codes)));
}

static size_t check_trace(int fail_tile, int fail_stage) {
    size_t at = 0;
    for (int first = 0; first < ROWS / TILE; first += FIXED_PREFILL_FFN_TILES) {
        for (int tile = first; tile < first + FIXED_PREFILL_FFN_TILES; ++tile) {
            for (int stage = 0; stage <= FIXED_PREFILL_STAGE_RMS2; ++stage) {
                CHECK(fixed_prefill_test_trace_tile(at) == tile);
                CHECK(fixed_prefill_test_trace_stage(at++) == stage);
                if (tile == fail_tile && stage == fail_stage) return at;
            }
        }
        for (int stage = FIXED_PREFILL_STAGE_GATE_UP; stage < FIXED_PREFILL_STAGE_COUNT; ++stage) {
            for (int tile = first; tile < first + FIXED_PREFILL_FFN_TILES; ++tile) {
                CHECK(fixed_prefill_test_trace_tile(at) == tile);
                CHECK(fixed_prefill_test_trace_stage(at++) == stage);
                if (tile == fail_tile && stage == fail_stage) return at;
            }
        }
    }
    return at;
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

    const int error_tiles[] = {0, 3, 7};
    for (size_t i = 0; i < sizeof error_tiles / sizeof error_tiles[0]; ++i) {
        const int tile = error_tiles[i];
        for (int stage = 0; stage < FIXED_PREFILL_STAGE_COUNT; ++stage) {
            memset(out, 0x5a, (size_t)ROWS * HIDDEN * sizeof(*out));
            memset(key, 0x5a, (size_t)ROWS * KV * sizeof(*key));
            memset(value, 0x5a, (size_t)ROWS * KV * sizeof(*value));
            fixed_prefill_test_fail_stage(tile, stage);
            CHECK(fixed_prefill_run(prefill, hidden, out, key, value) == DECODER_BLOCK_RESOURCE);
            CHECK(fixed_prefill_test_trace_count() == check_trace(tile, stage));
            for (size_t j = 0; j < (size_t)ROWS * HIDDEN; ++j) CHECK(out[j] == 0x5a5a);
            for (size_t j = 0; j < (size_t)ROWS * KV; ++j) CHECK(key[j] == 0x5a5a && value[j] == 0x5a5a);
        }
    }

    fixed_prefill_test_fail_stage(-1, -1);
#if defined(DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL) && \
    (!defined(FIXED_RMSNORM_INPUT_MUTATION) || FIXED_RMSNORM_INPUT_MUTATION != 1)
    {
        const size_t bad_pos[] = {0, (size_t)ROWS * HIDDEN / 4, (size_t)ROWS * HIDDEN / 2, (size_t)ROWS * HIDDEN - 1};
        const float bad_vals[] = {NAN, INFINITY, -INFINITY};
        for (size_t pi = 0; pi < sizeof bad_pos / sizeof bad_pos[0]; ++pi) {
            for (size_t vi = 0; vi < sizeof bad_vals / sizeof bad_vals[0]; ++vi) {
                memset(out, 0x5a, (size_t)ROWS * HIDDEN * sizeof(*out));
                memset(key, 0x5a, (size_t)ROWS * KV * sizeof(*key));
                memset(value, 0x5a, (size_t)ROWS * KV * sizeof(*value));
                hidden[bad_pos[pi]] = bad_vals[vi];
                CHECK(fixed_prefill_run(prefill, hidden, out, key, value) == DECODER_BLOCK_NONFINITE);
                for (size_t j = 0; j < (size_t)ROWS * HIDDEN; ++j) CHECK(out[j] == 0x5a5a);
                for (size_t j = 0; j < (size_t)ROWS * KV; ++j) CHECK(key[j] == 0x5a5a && value[j] == 0x5a5a);
                hidden[bad_pos[pi]] = 0.0f;
            }
        }
    }
#endif
    CHECK(fixed_prefill_run(prefill, hidden, out, key, value) == DECODER_BLOCK_OK);
    CHECK(fixed_prefill_test_trace_count() == check_trace(-1, -1));
    for (size_t row = 0; row < ROWS; ++row) {
        for (size_t col = 0; col < HIDDEN; ++col) CHECK(out[row * HIDDEN + col] == 32768 + row / TILE);
        for (size_t col = 0; col < KV; ++col) {
            CHECK(key[row * KV + col] == 32768 + row / TILE);
            CHECK(value[row * KV + col] == 32768 - row / TILE);
        }
    }

    free(value); free(key); free(out); free(hidden);
    fixed_prefill_destroy(prefill);
    CHECK(fixed_prefill_live_allocations() == 0);
    CHECK(fixed_prefill_reverse_cleanup_ok());
}

#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
static void test_row_dispatch(void) {
    struct fixed_projector *pool = NULL;
    CHECK(fixed_projector_create(&pool) == DECODER_BLOCK_OK);
    uint16_t input[5 * HIDDEN], actual[5 * HIDDEN], expected[5 * HIDDEN];
    for (size_t i = 0; i < 5 * HIDDEN; ++i) input[i] = (uint16_t)(30000 + i);
    for (size_t i = 0; i < HIDDEN; ++i) gamma1[i] = 0.25;
    const struct fixed_encoding e = encoding();
    const struct fixed_prefill_rms_work work = {input, gamma1, bias1, e, e, 1e-5, actual};
    for (size_t rows = 1; rows <= 5; ++rows) {
        memset(actual, 0x5a, sizeof actual);
        CHECK(fixed_pool_prefill_rows(pool, rows, FIXED_PREFILL_ROWS_RMS, &work) == 0);
        for (size_t row = 0; row < rows; ++row)
            CHECK(fixed_rmsnorm(input + row * HIDDEN, e, gamma1, bias1, HIDDEN,
                                1e-5, e, expected + row * HIDDEN) == 0);
        CHECK(!memcmp(actual, expected, rows * HIDDEN * sizeof(*actual)));
        for (size_t i = rows * HIDDEN; i < 5 * HIDDEN; ++i) CHECK(actual[i] == 0x5a5a);
    }
    const struct fixed_prefill_rms_work invalid = {input, gamma1, bias1, e, e, 0.0, actual};
    CHECK(fixed_pool_prefill_rows(pool, 5, FIXED_PREFILL_ROWS_RMS, &invalid) != 0);
    fixed_projector_destroy(pool);
}
#endif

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

#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL
static void test_swiglu_row_dispatch(void) {
    enum { TEST_ROWS = 512 };
    static uint16_t gate[TEST_ROWS * FFN] __attribute__((aligned(128)));
    static uint16_t up[TEST_ROWS * FFN] __attribute__((aligned(128)));
    static uint16_t expected[TEST_ROWS * FFN] __attribute__((aligned(128)));
    static uint16_t actual[TEST_ROWS * FFN] __attribute__((aligned(128)));
    static uint16_t table[65536] __attribute__((aligned(128)));
    struct fixed_projector *pool = NULL;
    CHECK(fixed_projector_create(&pool) == DECODER_BLOCK_OK);
    uint32_t seed = 0x18273645;
    for (size_t i = 0; i < 65536; ++i) table[i] = (uint16_t)(i * 13);
    for (size_t i = 0; i < (size_t)TEST_ROWS * FFN; ++i) {
        seed = seed * 1664525u + 1013904223u; gate[i] = (uint16_t)(seed >> 16);
        seed = seed * 1664525u + 1013904223u; up[i] = (uint16_t)(seed >> 16);
    }
    const struct fixed_encoding silu = {0.001, -12345}, up_encoding = {0.002, -54321};
    const struct fixed_encoding out = {0.0007, -34305};
    const struct fixed_prefill_swiglu_work work = {gate, up, table, silu, up_encoding, out, actual};
    const size_t row_counts[] = {1, 3, 5, 64, 256, 512};
    for (size_t i = 0; i < sizeof row_counts / sizeof row_counts[0]; ++i) {
        const size_t rows = row_counts[i], count = rows * FFN;
        memset(actual, 0x5a, sizeof actual);
        CHECK(!fixed_prefill_swiglu_hvx(gate, up, count, table, silu, up_encoding, out, expected));
        CHECK(!fixed_pool_prefill_rows(pool, rows, FIXED_PREFILL_ROWS_SWIGLU, &work));
        CHECK(!memcmp(actual, expected, count * sizeof(*actual)));
        if (count < (size_t)TEST_ROWS * FFN) CHECK(actual[count] == 0x5a5a);
    }
    struct fixed_prefill_swiglu_work invalid = work;
    invalid.out.scale = NAN;
    actual[0] = 1234;
    CHECK(fixed_pool_prefill_rows(pool, 5, FIXED_PREFILL_ROWS_SWIGLU, &invalid) != 0);
    CHECK(actual[0] == 1234);
    CHECK(fixed_prefill_swiglu_part(&work, 511, 2, 0) != 0);
    fixed_projector_destroy(pool);
}
#endif

int main(void) {
#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
    test_row_dispatch();
#endif
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
    test_input_encode_parts();
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL
    test_swiglu_row_dispatch();
#endif
    test_rope_in_place_output();
    test_create_failure_cleans_in_reverse();
    test_order_and_first_error_are_atomic();
    puts("FIXED_PREFILL_UNIT PASS");
    return 0;
}
