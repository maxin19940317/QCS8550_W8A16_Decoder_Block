// FastRPC session of the fixed-encoding route. The block copies both images, returns U16 codes for y and
// stores KV as U16 codes. One run is one token.
#include "decoder_block.h"
#include "fixed_block.h"
#include "fixed_profile.h"
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) || defined(DECODER_BLOCK_FIXED_NEXT_DUMP)
#include "fixed_prefill.h"
#endif
#include "qcs_decoder_block.h"
#include <AEEStdErr.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef DECODER_BLOCK_PROFILE
#include <HAP_perf.h>
_Static_assert((int)FIXED_SEGMENT_COUNT <= (int)DECODER_BLOCK_SEGMENTS, "response has too few tick slots");
uint64_t fixed_ticks_now(void) { return HAP_perf_get_qtimer_count(); }
#endif

enum { MAX_PROFILE_BYTES = 1 << 20, KV_ROW_BYTES = DECODER_BLOCK_KV * 2 };

struct session {
    struct fixed_block *block;
};

static int checked_mul_size(size_t a, size_t b, size_t *out) {
    if (a && b > SIZE_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int fixed_shape(int rows, int hidden_n, int y_n) {
    if (hidden_n < 0 || y_n < 0) return 0;
#ifdef DECODER_BLOCK_FIXED_T512
    if (rows != 1 && rows != DECODER_BLOCK_BATCH) return 0;
#else
    if (rows != 1) return 0;
#endif
    size_t elements, hidden_bytes, y_bytes;
    if (!checked_mul_size((size_t)rows, DECODER_BLOCK_HIDDEN, &elements) ||
        !checked_mul_size(elements, sizeof(float), &hidden_bytes) ||
        !checked_mul_size(elements, sizeof(uint16_t), &y_bytes) || hidden_bytes > INT_MAX || y_bytes > INT_MAX)
        return 0;
    return hidden_n == (int)hidden_bytes && y_n == (int)y_bytes;
}

int qcs_decoder_block_open(const char *uri, remote_handle64 *handle) {
    (void)uri;
    struct session *s = calloc(1, sizeof(*s));
    if (!s) return AEE_ENOMEMORY;
    *handle = (uintptr_t)s;
    return AEE_SUCCESS;
}

int qcs_decoder_block_close(remote_handle64 handle) {
    struct session *s = (void *)(uintptr_t)handle;
    if (!s) return AEE_EBADPARM;
    fixed_block_destroy(s->block);
    free(s);
    return AEE_SUCCESS;
}

// `constants` is the encoding profile of the session.
int qcs_decoder_block_load(remote_handle64 handle, const unsigned char *weight, int wn,
                           const unsigned char *constants, int cn, int *status) {
    struct session *s = (void *)(uintptr_t)handle;
    *status = DECODER_BLOCK_ARGUMENT;
    if (!s || s->block || wn != DECODER_BLOCK_WEIGHT_BYTES || cn <= 0 || cn > MAX_PROFILE_BYTES)
        return AEE_SUCCESS;
    *status = fixed_block_create(weight, (size_t)wn, constants, (size_t)cn, &s->block);
    return AEE_SUCCESS;
}

int qcs_decoder_block_run(remote_handle64 handle, int expected, int rows, const unsigned char *hidden, int hidden_n,
                          unsigned char *y, int y_n, unsigned char *response, int response_n) {
    struct session *s = (void *)(uintptr_t)handle;
    if (response_n != sizeof(struct decoder_block_response)) return AEE_EBADPARM;
    struct decoder_block_response reply = {.magic = DECODER_BLOCK_MAGIC, .version = DECODER_BLOCK_VERSION,
                                           .status = DECODER_BLOCK_ARGUMENT};
    if (s && s->block) {
        if (expected >= 0 && fixed_shape(rows, hidden_n, y_n) && !((uintptr_t)hidden & 3) &&
            !((uintptr_t)y & 1)) {
            reply.status = fixed_block_run(s->block, (unsigned)expected, (unsigned)rows, (const float *)hidden,
                                           (uint16_t *)y);
            if (reply.status == DECODER_BLOCK_OK) {
                reply.backend = DECODER_BLOCK_FIXED;
                reply.workers = DECODER_BLOCK_FIXED_WORKERS;
#ifdef DECODER_BLOCK_PROFILE
                memcpy(reply.ticks, fixed_ticks, sizeof(fixed_ticks));
#endif
            }
        }
        reply.length = fixed_block_length(s->block);
    }
    memcpy(response, &reply, sizeof(reply));
    return AEE_SUCCESS;
}

int qcs_decoder_block_truncate(remote_handle64 handle, int length, int *status) {
    struct session *s = (void *)(uintptr_t)handle;
    *status = s && s->block && length >= 0 ? fixed_block_truncate(s->block, length) : DECODER_BLOCK_ARGUMENT;
    return AEE_SUCCESS;
}

int qcs_decoder_block_read_kv(remote_handle64 handle, int length, unsigned char *key, int kn, unsigned char *value,
                              int vn) {
    struct session *s = (void *)(uintptr_t)handle;
    if (!s || !s->block || length <= 0 || length > DECODER_BLOCK_CAPACITY ||
        (unsigned)length != fixed_block_length(s->block) || kn != length * KV_ROW_BYTES || vn != kn ||
        (((uintptr_t)key | (uintptr_t)value) & 1))
        return AEE_EBADPARM;
    fixed_block_read_kv(s->block, (uint16_t *)key, (uint16_t *)value);
    return AEE_SUCCESS;
}

int qcs_decoder_block_read_dump(remote_handle64 handle, unsigned char *dump, int dump_n) {
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) || defined(DECODER_BLOCK_FIXED_NEXT_DUMP)
    struct session *s = (void *)(uintptr_t)handle;
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
#define ACTIVE_DUMP_CODES FIXED_NEXT_DUMP_CODES
#else
#define ACTIVE_DUMP_CODES FIXED_T512_DUMP_CODES
#endif
    if (!s || !s->block || !dump || dump_n != (int)(ACTIVE_DUMP_CODES * sizeof(uint16_t)) ||
        ((uintptr_t)dump & 1)) return AEE_EBADPARM;
    const int result = fixed_block_read_dump(s->block, (uint16_t *)dump, ACTIVE_DUMP_CODES) ? AEE_EBADPARM : AEE_SUCCESS;
#undef ACTIVE_DUMP_CODES
    return result;
#else
    (void)handle; (void)dump; (void)dump_n;
    return AEE_EBADPARM;
#endif
}

int qcs_decoder_block_write_kv(remote_handle64 handle, int length, const unsigned char *key, int kn,
                               const unsigned char *value, int vn, int *status) {
    struct session *s = (void *)(uintptr_t)handle;
    *status = DECODER_BLOCK_ARGUMENT;
    if (!s || !s->block || length < 0 || length > DECODER_BLOCK_CAPACITY || kn != length * KV_ROW_BYTES || vn != kn ||
        (((uintptr_t)key | (uintptr_t)value) & 1))
        return AEE_SUCCESS;
    *status = fixed_block_write_kv(s->block, length, (const uint16_t *)key, (const uint16_t *)value);
    return AEE_SUCCESS;
}
