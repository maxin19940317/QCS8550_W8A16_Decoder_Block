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

#ifdef DECODER_BLOCK_FIXED_PERF_BURST
#include <HAP_power.h>
static HAP_power_request_t fake_power_requests[2];
static void *fake_power_context;
static unsigned fake_power_set_calls, fake_power_destroy_calls;
static int fake_power_error;

int HAP_power_set(void *context, HAP_power_request_t *request) {
    CHECK(context && request && fake_power_set_calls < 2);
    fake_power_context = context;
    fake_power_requests[fake_power_set_calls++] = *request;
    const int rc = fake_power_error;
    fake_power_error = 0;
    return rc;
}

int HAP_power_destroy_client(void *context) {
    CHECK(context && context == fake_power_context);
    ++fake_power_destroy_calls;
    return 0;
}

static void reset_fake_power(void) {
    memset(fake_power_requests, 0, sizeof(fake_power_requests));
    fake_power_context = NULL;
    fake_power_set_calls = 0;
    fake_power_destroy_calls = 0;
    fake_power_error = 0;
}

static void check_burst_vote(const HAP_power_request_t *request) {
    const HAP_power_dcvs_v3_payload *dcvs = &request->dcvs_v3;
    CHECK(request->type == HAP_power_set_DCVS_v3);
    CHECK(dcvs->set_dcvs_enable && !dcvs->dcvs_enable);
    CHECK(dcvs->dcvs_option == HAP_DCVS_V2_PERFORMANCE_MODE);
    CHECK(dcvs->set_latency && dcvs->latency == 40);
    CHECK(dcvs->set_core_params && dcvs->core_params.target_corner == HAP_DCVS_VCORNER_MAX &&
          dcvs->core_params.min_corner == HAP_DCVS_VCORNER_MAX &&
          dcvs->core_params.max_corner == HAP_DCVS_VCORNER_MAX);
    CHECK(dcvs->set_bus_params && dcvs->bus_params.target_corner == HAP_DCVS_VCORNER_MAX &&
          dcvs->bus_params.min_corner == HAP_DCVS_VCORNER_MAX &&
          dcvs->bus_params.max_corner == HAP_DCVS_VCORNER_MAX);
}

static void check_reset_vote(const HAP_power_request_t *request) {
    const HAP_power_dcvs_v3_payload *dcvs = &request->dcvs_v3;
    CHECK(request->type == HAP_power_set_DCVS_v3);
    CHECK(dcvs->set_dcvs_enable && dcvs->dcvs_enable &&
          dcvs->dcvs_option == HAP_DCVS_V2_POWER_SAVER_MODE);
    CHECK(dcvs->set_latency && dcvs->latency == 65535);
    CHECK(dcvs->set_core_params && dcvs->set_bus_params && dcvs->set_dcvs_v3_params &&
          dcvs->set_sleep_disable);
}
#endif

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
#ifdef DECODER_BLOCK_FIXED_PERF_BURST
    CHECK(fake_power_set_calls == 0);
#endif
    RUN(0, 1, hidden, sizeof hidden, y, sizeof y);
    CHECK(reply.status == DECODER_BLOCK_ARGUMENT);
    CHECK(qcs_decoder_block_load(h, weights, wn - 4, profile, cn, &status) == AEE_SUCCESS && status);
#ifdef DECODER_BLOCK_FIXED_PERF_BURST
    fake_power_error = -71;
    CHECK(qcs_decoder_block_load(h, weights, wn, profile, cn, &status) == AEE_SUCCESS && status == DECODER_BLOCK_RESOURCE);
    CHECK(fake_power_set_calls == 2 && fake_power_destroy_calls == 1);
    check_reset_vote(&fake_power_requests[1]);
    reset_fake_power();
#endif
    CHECK(qcs_decoder_block_load(h, weights, wn, profile, cn, &status) == AEE_SUCCESS && !status);
#ifdef DECODER_BLOCK_FIXED_PERF_BURST
    CHECK(fake_power_set_calls == 1 && fake_power_context);
    check_burst_vote(&fake_power_requests[0]);
#endif
    CHECK(qcs_decoder_block_load(h, weights, wn, profile, cn, &status) == AEE_SUCCESS && status);

    for (int i = 0; i < 896; ++i) hidden[i] = (float)(i % 13 - 6) / 7.0f;
#ifdef DECODER_BLOCK_FIXED_T512
    memset(y512, 0xa5, sizeof y512);
#ifdef DECODER_BLOCK_FIXED_T512_MEMORY_TRACE
    extern struct decoder_fixed_memory_trace fixed_memory_trace;
    const struct decoder_fixed_memory_trace empty_trace = {0};
    fixed_memory_trace.tile[0].start[0] = 123;
    memcpy(y512_before, y512, sizeof y512);
    hidden512[0] = INFINITY;
    RUN(0, 512, hidden512, sizeof hidden512, y512, sizeof y512);
    CHECK(reply.status == DECODER_BLOCK_NONFINITE && reply.length == 0);
    CHECK(!memcmp(y512, y512_before, sizeof y512));
    CHECK(!memcmp(&reply.memory, &empty_trace, sizeof empty_trace));
    hidden512[0] = 0;
#endif
    RUN(0, 512, hidden512, sizeof hidden512, y512, sizeof y512);
    CHECK(reply.status == DECODER_BLOCK_OK && reply.length == 512 && reply.backend == DECODER_BLOCK_FIXED &&
          reply.workers == DECODER_BLOCK_FIXED_WORKERS);
    memcpy(y512_before, y512, sizeof y512);
    RUN(512, 2, hidden512, 2 * 896 * (int)sizeof(float), y512, 2 * 896 * (int)sizeof(uint16_t));
    CHECK(reply.status == DECODER_BLOCK_ARGUMENT && reply.length == 512 && !reply.backend && !reply.workers);
    CHECK(!memcmp(y512, y512_before, sizeof y512));
#ifdef DECODER_BLOCK_FIXED_T512_MEMORY_TRACE
    CHECK(!memcmp(&reply.memory, &empty_trace, sizeof empty_trace));
#endif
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
#ifdef DECODER_BLOCK_FIXED_PERF_BURST
    CHECK(fake_power_set_calls == 2 && fake_power_destroy_calls == 1);
    check_reset_vote(&fake_power_requests[1]);
#endif
    puts("fixed service: PASS");
    return 0;
}
