// The host commits staged codes only after every FastRPC and reply invariant passes.
#include "decoder_block.h"
#include "fixed_call.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

enum failure {
    GOOD,
    TRANSPORT,
    MAGIC,
    VERSION,
    BUSINESS,
    BACKEND,
    WORKERS,
    LENGTH
};

static enum failure failure;

int qcs_decoder_block_run(remote_handle64 handle, int expected, int rows, const unsigned char *hidden, int hidden_n,
                          unsigned char *y, int y_n, unsigned char *response, int response_n) {
    (void)handle;
    (void)hidden;
    CHECK(rows > 0 && hidden_n == rows * DECODER_BLOCK_HIDDEN * (int)sizeof(float));
    CHECK(y_n == rows * DECODER_BLOCK_HIDDEN * (int)sizeof(uint16_t));
    CHECK(response_n == (int)sizeof(struct decoder_block_response));
    memset(y, 0x34, (size_t)y_n);
    struct decoder_block_response reply = {
        .magic = DECODER_BLOCK_MAGIC,
        .version = DECODER_BLOCK_VERSION,
        .status = DECODER_BLOCK_OK,
        .backend = DECODER_BLOCK_FIXED,
        .workers = DECODER_BLOCK_FIXED_WORKERS,
        .length = (unsigned)expected + (unsigned)rows,
    };
    if (failure == MAGIC) reply.magic ^= 1;
    if (failure == VERSION) reply.version ^= 1;
    if (failure == BUSINESS) reply.status = DECODER_BLOCK_ARGUMENT;
    if (failure == BACKEND) reply.backend = 0;
    if (failure == WORKERS) reply.workers--;
    if (failure == LENGTH) reply.length--;
    memcpy(response, &reply, sizeof(reply));
    return failure == TRANSPORT ? 7 : 0;
}

int main(void) {
    static float input[512 * DECODER_BLOCK_HIDDEN];
    static uint16_t stage[512 * DECODER_BLOCK_HIDDEN];
    static uint16_t output[512 * DECODER_BLOCK_HIDDEN];
    static uint16_t before[512 * DECODER_BLOCK_HIDDEN];
    struct decoder_block_response reply;
    int transport;
    memset(output, 0xa5, sizeof(output));
    memcpy(before, output, sizeof(output));
    for (failure = TRANSPORT; failure <= LENGTH; failure++) {
        CHECK(!decoder_block_fixed_batch_call(1, 0, 512, input, stage, output, &reply, &transport));
        CHECK(!memcmp(output, before, sizeof(output)));
    }
    failure = GOOD;
    CHECK(decoder_block_fixed_batch_call(1, 0, 512, input, stage, output, &reply, &transport));
    CHECK(!transport && output[0] == 0x3434 && output[512 * DECODER_BLOCK_HIDDEN - 1] == 0x3434);
    memset(output, 0xa5, sizeof(output));
    memcpy(before, output, sizeof(output));
    CHECK(!decoder_block_fixed_batch_call(1, UINT_MAX, 2, input, stage, output, &reply, &transport));
    CHECK(!memcmp(output, before, sizeof(output)));
    CHECK(!decoder_block_fixed_batch_call(1, 0, UINT_MAX, input, stage, output, &reply, &transport));
    CHECK(!memcmp(output, before, sizeof(output)));
    puts("fixed call guard: PASS");
    return 0;
}
