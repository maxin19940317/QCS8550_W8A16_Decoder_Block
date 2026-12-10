// Native test of decoder_block_call with a stubbed RPC: every failure leaves the whole output untouched.
#include "call_guard.h"
#include <stdio.h>

enum { ROWS = 3, FAULTS = 8 };
static int fault;

int qcs_decoder_block_run(remote_handle64 h, int expected, int rows, const unsigned char *in, int in_n,
                 unsigned char *y, int y_n, unsigned char *response, int response_n) {
    (void)h; (void)in; (void)in_n; (void)response_n;
    struct decoder_block_response r = {.magic = DECODER_BLOCK_MAGIC, .version = DECODER_BLOCK_VERSION, .status = DECODER_BLOCK_OK,
                            .backend = DECODER_BLOCK_BACKEND, .workers = 1, .length = (expected & 0xffff) + rows};
    float *out = (float *)y;
    for (int i = 0; i < y_n / 4; ++i) out[i] = (float)i;
    if (fault == 2) r.magic ^= 1;
    if (fault == 3) r.status = DECODER_BLOCK_BLOCK_NUMERIC;
    if (fault == 4) r.backend = 0;
    if (fault == 5) r.workers = 2;
    if (fault == 6) r.length += 1;
    if (fault == 7) out[y_n / 4 - 1] = NAN;
    memcpy(response, &r, sizeof(r));
    return fault == 1 ? -1 : 0;
}

int main(void) {
    static float input[ROWS * DECODER_BLOCK_HIDDEN], stage[ROWS * DECODER_BLOCK_HIDDEN], output[(ROWS + 1) * DECODER_BLOCK_HIDDEN];
    static unsigned char poison[sizeof(output)];
    memset(poison, 0x5a, sizeof(poison));
    int failed = 0;
    for (fault = 0; fault < FAULTS; ++fault) {
        struct decoder_block_response reply;
        int transport;
        memcpy(output, poison, sizeof(output));
        const int ok = decoder_block_call(0, 5, 5, ROWS, 1, input, stage, output, &reply, &transport);
        int good = ok == !fault;
        if (fault) good = good && !memcmp(output, poison, sizeof(output));
        else good = good && !memcmp(output, stage, sizeof(stage)) &&
                    !memcmp(output + ROWS * DECODER_BLOCK_HIDDEN, poison, DECODER_BLOCK_HIDDEN * 4);
        if (!good) { printf("FAIL fault=%d\n", fault); ++failed; }
    }
    printf("host_call cases=%d failed=%d\n", FAULTS, failed);
    return failed != 0;
}
