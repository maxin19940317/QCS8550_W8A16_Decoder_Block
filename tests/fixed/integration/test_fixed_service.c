// The fixed-route RPC methods reject bad shapes without touching the session. Runs on the host.
// usage: test_fixed_service WEIGHTS PROFILE_C512
#include "decoder_block.h"
#include "qcs_decoder_block.h"
#include <AEEStdErr.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static unsigned char *load(const char *path, int *bytes) {
    FILE *f = fopen(path, "rb");
    CHECK(f && !fseek(f, 0, SEEK_END));
    const long size = ftell(f);
    unsigned char *data = malloc((size_t)size);
    CHECK(data && !fseek(f, 0, SEEK_SET) && fread(data, 1, (size_t)size, f) == (size_t)size);
    fclose(f);
    *bytes = (int)size;
    return data;
}

static float hidden[896];
static uint16_t y[896];
#ifndef DECODER_BLOCK_FIXED_T512
static uint16_t y_before[896], k[128], v[128], k_read[256], v_read[256];
#endif
static float hidden512[512 * 896];
static uint16_t y512[512 * 896], y512_before[512 * 896];
static struct decoder_block_response reply;

#define RUN(expected, rows, hidden_ptr, hidden_bytes, y_ptr, y_bytes) \
    CHECK(qcs_decoder_block_run(h, expected, rows, (const unsigned char *)(hidden_ptr), hidden_bytes, \
                                (unsigned char *)(y_ptr), y_bytes, (unsigned char *)&reply, sizeof reply) == AEE_SUCCESS)

int main(int argc, char **argv) {
    CHECK(argc == 3);
    int wn, cn, status;
    unsigned char *weights = load(argv[1], &wn), *profile = load(argv[2], &cn);
    remote_handle64 h;
    CHECK(qcs_decoder_block_open("", &h) == AEE_SUCCESS);
    RUN(0, 1, hidden, sizeof hidden, y, sizeof y);
    CHECK(reply.status == DECODER_BLOCK_ARGUMENT);
    CHECK(qcs_decoder_block_load(h, weights, wn - 4, profile, cn, &status) == AEE_SUCCESS && status);
    CHECK(qcs_decoder_block_load(h, weights, wn, profile, cn, &status) == AEE_SUCCESS && !status);
    CHECK(qcs_decoder_block_load(h, weights, wn, profile, cn, &status) == AEE_SUCCESS && status);

    for (int i = 0; i < 896; ++i) hidden[i] = (float)(i % 13 - 6) / 7.0f;
#ifdef DECODER_BLOCK_FIXED_T512
    memset(y512, 0xa5, sizeof y512);
    RUN(0, 512, hidden512, sizeof hidden512, y512, sizeof y512);
    CHECK(reply.status == DECODER_BLOCK_OK && reply.length == 512 && reply.backend == DECODER_BLOCK_FIXED &&
          reply.workers == DECODER_BLOCK_FIXED_WORKERS);
    memcpy(y512_before, y512, sizeof y512);
    RUN(512, 2, hidden512, 2 * 896 * (int)sizeof(float), y512, 2 * 896 * (int)sizeof(uint16_t));
    CHECK(reply.status == DECODER_BLOCK_ARGUMENT && reply.length == 512 && !reply.backend && !reply.workers);
    CHECK(!memcmp(y512, y512_before, sizeof y512));
    RUN(512, 1, hidden, sizeof hidden, y, sizeof y);
    CHECK(reply.status == DECODER_BLOCK_OK && reply.length == 513 && reply.backend == DECODER_BLOCK_FIXED &&
          reply.workers == DECODER_BLOCK_FIXED_WORKERS);
    CHECK(qcs_decoder_block_truncate(h, 0, &status) == AEE_SUCCESS && !status);
#else
    RUN(0, 1, hidden, sizeof hidden, y, sizeof y);
    CHECK(reply.status == DECODER_BLOCK_OK && reply.length == 1 && reply.backend == DECODER_BLOCK_FIXED &&
          reply.workers == DECODER_BLOCK_FIXED_WORKERS && reply.magic == DECODER_BLOCK_MAGIC);
    memcpy(y_before, y, sizeof y);
    RUN(1, 2, hidden, sizeof hidden, y, sizeof y);  // One token per call.
    CHECK(reply.status == DECODER_BLOCK_ARGUMENT && reply.length == 1 && !reply.backend && !reply.workers);
    CHECK(!memcmp(y, y_before, sizeof y));
    RUN(1, 1, hidden, sizeof hidden - 4, y, sizeof y);
    CHECK(reply.status == DECODER_BLOCK_ARGUMENT && reply.length == 1 && !reply.backend && !reply.workers &&
          !memcmp(y, y_before, sizeof y));
    RUN(1, 1, hidden, sizeof hidden, y, sizeof y - 2);
    CHECK(reply.status == DECODER_BLOCK_ARGUMENT && reply.length == 1 && !reply.backend && !reply.workers);
    CHECK(!memcmp(y, y_before, sizeof y));
    memset(y512, 0xa5, sizeof y512);
    memcpy(y512_before, y512, sizeof y512);
    RUN(1, 512, hidden512, sizeof hidden512, y512, sizeof y512);
    CHECK(reply.status == DECODER_BLOCK_ARGUMENT && reply.length == 1 && !reply.backend && !reply.workers);
    CHECK(!memcmp(y512, y512_before, sizeof y512));
    hidden[0] = INFINITY;
    RUN(1, 1, hidden, sizeof hidden, y, sizeof y);
    CHECK(reply.status == DECODER_BLOCK_NONFINITE && reply.length == 1 && !reply.backend && !reply.workers);
    CHECK(!memcmp(y, y_before, sizeof y));

    CHECK(qcs_decoder_block_read_kv(h, 1, (unsigned char *)k, sizeof k, (unsigned char *)v, sizeof v) == AEE_SUCCESS);
    CHECK(qcs_decoder_block_read_kv(h, 2, (unsigned char *)k_read, sizeof k_read, (unsigned char *)v_read,
                                    sizeof v_read) == AEE_EBADPARM);
    CHECK(qcs_decoder_block_write_kv(h, 2, (unsigned char *)k, sizeof k, (unsigned char *)v, sizeof v, &status) ==
          AEE_SUCCESS && status == DECODER_BLOCK_ARGUMENT);
    k[3] ^= 5;
    CHECK(qcs_decoder_block_write_kv(h, 1, (unsigned char *)k, sizeof k, (unsigned char *)v, sizeof v, &status) ==
          AEE_SUCCESS && !status);
    CHECK(qcs_decoder_block_read_kv(h, 1, (unsigned char *)k_read, sizeof k, (unsigned char *)v_read, sizeof v) ==
          AEE_SUCCESS && !memcmp(k_read, k, sizeof k));
    CHECK(qcs_decoder_block_truncate(h, 2, &status) == AEE_SUCCESS && status == DECODER_BLOCK_ARGUMENT);
    CHECK(qcs_decoder_block_truncate(h, 0, &status) == AEE_SUCCESS && !status);
#endif
    CHECK(qcs_decoder_block_close(h) == AEE_SUCCESS);
    puts("fixed service: PASS");
    return 0;
}
