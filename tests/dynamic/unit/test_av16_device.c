// Device regression using registered input tensors. Future mutations exist only in process memory.
#include "decoder_block.h"
#include "call_guard.h"
#include "qcs_decoder_block.h"
#include <remote.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *read_exact(const char *path, size_t bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    void *p = malloc(bytes);
    if (!p || fread(p, 1, bytes, f) != bytes || fgetc(f) != EOF || ferror(f)) {
        free(p);
        p = NULL;
    }
    if (fclose(f)) { free(p); return NULL; }
    return p;
}

int main(void) {
    enum { ROWS = DECODER_BLOCK_BATCH, H = DECODER_BLOCK_HIDDEN, V = DECODER_BLOCK_KV };
    const size_t hidden_bytes = (size_t)ROWS * H * sizeof(float);
    const size_t kv_bytes = (size_t)ROWS * V * sizeof(float);
    void *weights = read_exact("../weights.bin", DECODER_BLOCK_WEIGHT_BYTES);
    void *constants = read_exact("../constants.bin", DECODER_BLOCK_CONSTANT_BYTES);
    float *input = read_exact("../hidden_short.f32", hidden_bytes);
    float *stage = malloc(hidden_bytes), *output = malloc(hidden_bytes), *baseline = malloc(hidden_bytes);
    float *key = malloc(kv_bytes), *value = malloc(kv_bytes);
    float *key0 = malloc(kv_bytes), *value0 = malloc(kv_bytes);
    remote_handle64 handle = 0;
    int opened = 0, result = 1, business = -1, transport = -1;
    struct decoder_block_response reply = {0};
    if (!weights || !constants || !input || !stage || !output || !baseline ||
        !key || !value || !key0 || !value0) goto done;
    struct remote_rpc_control_unsigned_module ctl = {CDSP_DOMAIN_ID, 1};
    if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &ctl, sizeof(ctl)) ||
        qcs_decoder_block_open(qcs_decoder_block_URI CDSP_DOMAIN, &handle)) goto done;
    opened = 1;
    if (qcs_decoder_block_load(handle, weights, DECODER_BLOCK_WEIGHT_BYTES, constants,
                               DECODER_BLOCK_CONSTANT_BYTES, &business) || business) goto done;
    if (!decoder_block_call(handle, 0, 0, ROWS, DECODER_BLOCK_WORKERS, input, stage,
                            baseline, &reply, &transport) ||
        qcs_decoder_block_read_kv(handle, ROWS, (unsigned char *)key0, kv_bytes,
                                  (unsigned char *)value0, kv_bytes)) goto done;
    const unsigned boundaries[] = {30, 31, 32, 63, 64, 127, 255, 510};
    for (unsigned test = 0; test < sizeof(boundaries) / sizeof(boundaries[0]); ++test) {
        const unsigned boundary = boundaries[test];
        for (size_t i = (size_t)(boundary + 1) * H; i < (size_t)ROWS * H; ++i)
            input[i] += 0.125f;
        if (qcs_decoder_block_truncate(handle, 0, &business) || business ||
            !decoder_block_call(handle, 0, 0, ROWS, DECODER_BLOCK_WORKERS, input, stage,
                                output, &reply, &transport) ||
            qcs_decoder_block_read_kv(handle, ROWS, (unsigned char *)key, kv_bytes,
                                      (unsigned char *)value, kv_bytes)) goto done;
        const size_t prefix = boundary + 1;
        if (memcmp(output, baseline, prefix * H * sizeof(float)) ||
            memcmp(key, key0, prefix * V * sizeof(float)) ||
            memcmp(value, value0, prefix * V * sizeof(float)) ||
            !memcmp(output + prefix * H, baseline + prefix * H, (ROWS - prefix) * H * sizeof(float))) {
            fprintf(stderr, "causality failed at row %u\n", boundary);
            goto done;
        }
        // Addition/subtraction is not generally reversible for FP32; restore the registered input.
        free(input);
        input = read_exact("../hidden_short.f32", hidden_bytes);
        if (!input) goto done;
        printf("causality row=%u PASS\n", boundary);
    }
    if (qcs_decoder_block_truncate(handle, 0, &business) || business) goto done;
    input[ROWS * H - 1] = NAN;
    for (size_t i = 0; i < (size_t)ROWS * H; ++i) output[i] = 17.0f;
    if (decoder_block_call(handle, 0, 0, ROWS, DECODER_BLOCK_WORKERS, input, stage,
                           output, &reply, &transport) || transport ||
        reply.status != DECODER_BLOCK_NONFINITE || reply.length != 0) goto done;
    for (size_t i = 0; i < (size_t)ROWS * H; ++i) if (output[i] != 17.0f) goto done;
    free(input);
    input = read_exact("../hidden_short.f32", hidden_bytes);
    if (!input ||
        !decoder_block_call(handle, 0, 0, ROWS, DECODER_BLOCK_WORKERS, input, stage,
                            output, &reply, &transport) ||
        qcs_decoder_block_read_kv(handle, ROWS, (unsigned char *)key, kv_bytes,
                                  (unsigned char *)value, kv_bytes) ||
        memcmp(output, baseline, hidden_bytes) || memcmp(key, key0, kv_bytes) ||
        memcmp(value, value0, kv_bytes)) goto done;
    printf("failed-call no-commit PASS\n");
    result = 0;
done:
    if (opened && qcs_decoder_block_close(handle)) result = 1;
    free(value0);
    free(key0);
    free(value);
    free(key);
    free(baseline);
    free(output);
    free(stage);
    free(input);
    free(constants);
    free(weights);
    if (result) fprintf(stderr, "AV16 device regression failed, transport=%d status=%u length=%u\n",
                        transport, reply.status, reply.length);
    return result;
}
