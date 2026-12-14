#include "decoder_block.h"
#include "fixed_prefill.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum { HIDDEN = 896, KV = 128, FFN = 4864, ROWS = 512 };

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

int main(void) {
    struct fixed_prefill_config config;
    fixture(&config);
    fixed_prefill_test_reset();
    struct fixed_prefill *prefill = NULL;
    CHECK(fixed_prefill_create(&config, &prefill) == DECODER_BLOCK_OK);
    float *hidden = calloc((size_t)ROWS * HIDDEN, sizeof(*hidden));
    uint16_t *out = malloc((size_t)ROWS * HIDDEN * sizeof(*out));
    uint16_t *key = malloc((size_t)ROWS * KV * sizeof(*key));
    uint16_t *value = malloc((size_t)ROWS * KV * sizeof(*value));
    CHECK(hidden && out && key && value);
    memset(out, 0x5a, (size_t)ROWS * HIDDEN * sizeof(*out));
    memset(key, 0x5a, (size_t)ROWS * KV * sizeof(*key));
    memset(value, 0x5a, (size_t)ROWS * KV * sizeof(*value));

    CHECK(fixed_prefill_run(prefill, hidden, out, key, value) == DECODER_BLOCK_DIAGNOSTIC_STOP);
    CHECK(fixed_prefill_test_trace_count() == 8u * (FIXED_PREFILL_STAGE_RMS1 + 1u));
    for (size_t i = 0; i < (size_t)ROWS * HIDDEN; ++i) CHECK(out[i] == 0x5a5a);
    for (size_t i = 0; i < (size_t)ROWS * KV; ++i) CHECK(key[i] == 0x5a5a && value[i] == 0x5a5a);
    size_t count = 0;
    CHECK(fixed_prefill_dump(prefill, &count) != NULL && count == FIXED_T512_DUMP_CODES);

    free(value); free(key); free(out); free(hidden);
    fixed_prefill_destroy(prefill);
    CHECK(fixed_prefill_live_allocations() == 0);
    CHECK(fixed_prefill_reverse_cleanup_ok());
    puts("FIXED_PREFILL_DIAGNOSTIC_UNIT PASS");
    return 0;
}
