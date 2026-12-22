// One fixed-route call as the caller sees it: the U16 output is committed only after the transport and the
// reply envelope have been checked.
#ifndef QCS_DECODER_BLOCK_HOST_FIXED_CALL_H
#define QCS_DECODER_BLOCK_HOST_FIXED_CALL_H
#include "decoder_block.h"
#include "qcs_decoder_block.h"
#include <AEEStdErr.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

// Keep the remote handle alive when resource cleanup fails, so release can be retried.
static inline int decoder_block_fixed_close_call(remote_handle64 handle) {
    int status = -1;
    const int rc = qcs_decoder_block_release(handle, &status);
    if (rc || status) return rc ? rc : status;
    return qcs_decoder_block_close(handle);
}

// Recoverable close: retries retryable release errors while keeping handle alive, and separates
// release status from raw close ambiguity. On non-zero return, handle must not be reused for run;
// if *release_rc_out or *release_status_out is non-zero, close was not called and release may be retried.
static inline int decoder_block_fixed_close_retry_call(remote_handle64 handle, unsigned max_attempts,
        int *release_rc_out, int *release_status_out, int *close_rc_out) {
    int rrc = AEE_EBADPARM, rstatus = -1, crc = 0;
    if (max_attempts == 0) max_attempts = 1;
    for (unsigned attempt = 0; attempt < max_attempts; ++attempt) {
        rstatus = -1;
        rrc = qcs_decoder_block_release(handle, &rstatus);
        if (!rrc && !rstatus) break;
    }
    if (!rrc && !rstatus) crc = qcs_decoder_block_close(handle);
    if (release_rc_out) *release_rc_out = rrc;
    if (release_status_out) *release_status_out = rstatus;
    if (close_rc_out) *close_rc_out = crc;
    if (rrc) return rrc;
    if (rstatus) return rstatus;
    return crc;
}

static inline int decoder_block_ranges_overlap(const void *a, size_t an, const void *b, size_t bn) {
    if (!an || !bn) return 0;
    const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
    if (pa > UINTPTR_MAX - an || pb > UINTPTR_MAX - bn) return 1;
    return pa < pb + bn && pb < pa + an;
}

// KV export is outside the timed data-plane call. FastRPC may overwrite rout buffers on error.
// Precondition: key and value must not overlap.
static inline int decoder_block_fixed_read_kv_call(remote_handle64 handle, int length,
        unsigned char *key, int kn, unsigned char *value, int vn) {
    if (!key || !value || length <= 0 || length > DECODER_BLOCK_CAPACITY ||
        kn != length * DECODER_BLOCK_KV * (int)sizeof(uint16_t) || vn != kn ||
        (((uintptr_t)key | (uintptr_t)value) & 1)) return AEE_EBADPARM;
    const size_t bytes = (size_t)kn;
    if (bytes > SIZE_MAX / 2 || decoder_block_ranges_overlap(key, bytes, value, bytes)) return AEE_EBADPARM;
    unsigned char *stage = malloc(bytes * 2);
    if (!stage) return AEE_ENOMEMORY;
    const int rc = qcs_decoder_block_read_kv(handle, length, stage, kn, stage + bytes, vn);
    if (!rc) {
        memcpy(key, stage, bytes);
        memcpy(value, stage + bytes, bytes);
    }
    free(stage);
    return rc;
}

// Typed call outcome separating commit certainty from engine health (R11-P1-02):
// - OK: committed, output copied, length advanced, engine healthy.
// - LOCAL_INVALID: rejected before RPC, engine untouched.
// - REJECTED: documented non-committing business rejection with unchanged length; engine healthy.
// - UNKNOWN: transport failure, unrecognized status, or malformed envelope; commit & health unknown -> POISONED.
// - POISONED: client already poisoned or closed; blocked locally without issuing RPC.
// - ENGINE_FAULT: proven non-committing (length == expected) terminal accelerator/DMA fault -> POISONED.
enum decoder_block_fixed_call_outcome {
    DECODER_BLOCK_FIXED_CALL_OK = 0,
    DECODER_BLOCK_FIXED_CALL_LOCAL_INVALID = 1,
    DECODER_BLOCK_FIXED_CALL_REJECTED = 2,
    DECODER_BLOCK_FIXED_CALL_UNKNOWN = 3,
    DECODER_BLOCK_FIXED_CALL_POISONED = 4,
    DECODER_BLOCK_FIXED_CALL_ENGINE_FAULT = 5,
};

// Explicit allowlist of documented non-committing business rejection statuses for the fixed route
// (R10-P1-01). Any unrecognized status (e.g. 999, dynamic-only numeric codes, or diagnostic stop in
// non-diagnostic builds) is untrusted and MUST be classified as DECODER_BLOCK_FIXED_CALL_UNKNOWN.
static inline int decoder_block_fixed_status_is_known_rejection(uint32_t status) {
#ifdef FIXED_CALL_MUTATION_SKIP_STATUS_ALLOWLIST
    return status != DECODER_BLOCK_OK;
#else
    switch (status) {
        case DECODER_BLOCK_ARGUMENT:
        case DECODER_BLOCK_NONFINITE:
        case DECODER_BLOCK_RESOURCE:
        case DECODER_BLOCK_FORMAT:
            return 1;
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) || defined(DECODER_BLOCK_FIXED_NEXT_DUMP)
        case DECODER_BLOCK_DIAGNOSTIC_STOP:
            return 1;
#endif
        default:
            return 0;
    }
#endif
}

// `stage` and `output` hold rows * DECODER_BLOCK_HIDDEN codes and must be disjoint from each other
// and from `input`. Output is committed ONLY on DECODER_BLOCK_FIXED_CALL_OK.
// Unknown completion contract (R9-P1-03 / R10-P1-01): BOTH `*transport != 0` AND any malformed or
// untrusted reply envelope (invalid magic/version, unrecognized status, mismatched backend/workers,
// or unexpected length) after RPC return DECODER_BLOCK_FIXED_CALL_UNKNOWN. Remote DSP commit state
// is UNKNOWN; callers MUST poison the session and reconcile via close-retry + reopen/reload rather
// than retrying old `expected`.
static inline enum decoder_block_fixed_call_outcome decoder_block_fixed_batch_call_checked(
        remote_handle64 handle, unsigned expected, unsigned rows,
        const float *input, uint16_t *stage, uint16_t *output,
        struct decoder_block_response *reply, int *transport) {
    if (!input || !stage || !output || !reply || !transport) return DECODER_BLOCK_FIXED_CALL_LOCAL_INVALID;
    memset(reply, 0, sizeof(*reply));
    *transport = -1;
    if (!rows || expected > INT_MAX || rows > INT_MAX || rows > UINT_MAX - expected)
        return DECODER_BLOCK_FIXED_CALL_LOCAL_INVALID;
    const size_t width = DECODER_BLOCK_HIDDEN;
    if ((size_t)rows > SIZE_MAX / width) return DECODER_BLOCK_FIXED_CALL_LOCAL_INVALID;
    const size_t elements = (size_t)rows * width;
    if (elements > (size_t)INT_MAX / sizeof(*input) || elements > (size_t)INT_MAX / sizeof(*stage))
        return DECODER_BLOCK_FIXED_CALL_LOCAL_INVALID;
    const size_t input_bytes = elements * sizeof(*input), output_bytes = elements * sizeof(*stage);
    if (decoder_block_ranges_overlap(stage, output_bytes, output, output_bytes) ||
        decoder_block_ranges_overlap(input, input_bytes, stage, output_bytes) ||
        decoder_block_ranges_overlap(input, input_bytes, output, output_bytes))
        return DECODER_BLOCK_FIXED_CALL_LOCAL_INVALID;
    memset(stage, 0xff, output_bytes);
    *transport = qcs_decoder_block_run(handle, (int)expected, (int)rows, (const unsigned char *)input,
                                       (int)input_bytes, (unsigned char *)stage, (int)output_bytes,
                                       (unsigned char *)reply, sizeof(*reply));
    if (*transport != 0) return DECODER_BLOCK_FIXED_CALL_UNKNOWN;
    if (reply->magic != DECODER_BLOCK_MAGIC || reply->version != DECODER_BLOCK_VERSION)
        return DECODER_BLOCK_FIXED_CALL_UNKNOWN;
    if (reply->status == DECODER_BLOCK_OK) {
        if (reply->backend != DECODER_BLOCK_FIXED || reply->workers != DECODER_BLOCK_FIXED_WORKERS ||
            reply->length != expected + rows)
            return DECODER_BLOCK_FIXED_CALL_UNKNOWN;
        memcpy(output, stage, output_bytes);
        return DECODER_BLOCK_FIXED_CALL_OK;
    }
    // R11-P1-02: Separate commit certainty from engine health. DECODER_BLOCK_ENGINE_FAULT with
    // exact non-OK envelope and unchanged length proves KV was NOT committed, yet marks the engine
    // non-reusable (caller MUST poison and tear down rather than retrying compute).
    if (reply->status == DECODER_BLOCK_ENGINE_FAULT) {
        if (reply->backend == 0 && reply->workers == 0 && reply->length == expected)
            return DECODER_BLOCK_FIXED_CALL_ENGINE_FAULT;
        return DECODER_BLOCK_FIXED_CALL_UNKNOWN;
    }
    // R10-P1-01: Only allowlisted fixed-route business rejection statuses with service_fixed.c's
    // exact non-OK envelope (backend == 0, workers == 0) and unchanged length qualify as REJECTED.
    if (!decoder_block_fixed_status_is_known_rejection(reply->status))
        return DECODER_BLOCK_FIXED_CALL_UNKNOWN;
    if (reply->backend != 0 || reply->workers != 0)
        return DECODER_BLOCK_FIXED_CALL_UNKNOWN;
    if (reply->length == expected) return DECODER_BLOCK_FIXED_CALL_REJECTED;
    return DECODER_BLOCK_FIXED_CALL_UNKNOWN;
}

static inline int decoder_block_fixed_batch_call(remote_handle64 handle, unsigned expected, unsigned rows,
                                                 const float *input, uint16_t *stage, uint16_t *output,
                                                 struct decoder_block_response *reply, int *transport) {
    return decoder_block_fixed_batch_call_checked(handle, expected, rows, input, stage, output, reply, transport)
           == DECODER_BLOCK_FIXED_CALL_OK;
}

// Explicit lifecycle states for single-owner recoverable client (R10-P1-03).
// Thread-safety contract: single-owner / externally serialized on Host; concurrent calls on the
// same client struct without external serialization are undefined.
enum decoder_block_fixed_client_state {
    DECODER_BLOCK_FIXED_CLIENT_CLOSED = 0,
    DECODER_BLOCK_FIXED_CLIENT_OPEN = 1,
    DECODER_BLOCK_FIXED_CLIENT_READY = 2,
    DECODER_BLOCK_FIXED_CLIENT_POISONED = 3,
    DECODER_BLOCK_FIXED_CLIENT_RELEASE_PENDING = 4,
    DECODER_BLOCK_FIXED_CLIENT_CLOSE_UNKNOWN = 5,
};

// Recoverable session state machine for long-lived clients (R9-P1-03 / R10-P1-03):
// - Tracks explicit lifecycle state, handle validity, expected KV length, and poison status.
// - Automatically poisons on DECODER_BLOCK_FIXED_CALL_UNKNOWN (transport error, unknown status, or
//   malformed/untrusted reply envelope).
// - Separates RELEASE_PENDING (handle still open, release retryable) from CLOSE_UNKNOWN (release
//   succeeded, raw close failed/ambiguous — handle must NOT be released or run again).
struct decoder_block_fixed_client {
    remote_handle64 handle;
    unsigned length;
    enum decoder_block_fixed_client_state state;
    int open;
    int loaded;
    int poisoned;
    int last_release_rc;
    int last_release_status;
    int last_close_rc;
};

static inline void decoder_block_fixed_client_init(struct decoder_block_fixed_client *c) {
    if (c) memset(c, 0, sizeof(*c));
}

static inline int decoder_block_fixed_client_open(struct decoder_block_fixed_client *c, const char *uri) {
    if (!c || !uri) return AEE_EBADPARM;
    if (c->state != DECODER_BLOCK_FIXED_CLIENT_CLOSED || c->open || c->poisoned) return AEE_EITEMBUSY;
    remote_handle64 h = 0;
    const int rc = qcs_decoder_block_open(uri, &h);
    if (rc) return rc;
    c->handle = h;
    c->length = 0;
    c->open = 1;
    c->loaded = 0;
    c->poisoned = 0;
    c->state = DECODER_BLOCK_FIXED_CLIENT_OPEN;
    return 0;
}

static inline int decoder_block_fixed_client_load(struct decoder_block_fixed_client *c,
        const unsigned char *weights, int weights_n, const unsigned char *constants, int constants_n,
        int *status_out) {
    if (!c || !weights || !constants || weights_n <= 0 || constants_n <= 0) return AEE_EBADPARM;
    if (c->state != DECODER_BLOCK_FIXED_CLIENT_OPEN || !c->open || c->loaded || c->poisoned)
        return AEE_EITEMBUSY;
    int st = -1;
    const int rc = qcs_decoder_block_load(c->handle, weights, weights_n, constants, constants_n, &st);
    if (status_out) *status_out = st;
    if (rc) {
        c->poisoned = 1;
        c->state = DECODER_BLOCK_FIXED_CLIENT_POISONED;
        return rc;
    }
    if (st == DECODER_BLOCK_OK) {
        c->loaded = 1;
        c->length = 0;
        c->state = DECODER_BLOCK_FIXED_CLIENT_READY;
        return 0;
    }
    if (!decoder_block_fixed_status_is_known_rejection((uint32_t)st)) {
        c->poisoned = 1;
        c->state = DECODER_BLOCK_FIXED_CLIENT_POISONED;
    }
    return st;
}

static inline int decoder_block_fixed_client_truncate(struct decoder_block_fixed_client *c,
        unsigned new_length, int *status_out) {
    if (!c || new_length > INT_MAX) return AEE_EBADPARM;
    if (c->poisoned || !c->open || !c->loaded || c->state != DECODER_BLOCK_FIXED_CLIENT_READY)
        return AEE_EITEMBUSY;
    int st = -1;
    const int rc = qcs_decoder_block_truncate(c->handle, (int)new_length, &st);
    if (status_out) *status_out = st;
    if (rc) {
        c->poisoned = 1;
        c->state = DECODER_BLOCK_FIXED_CLIENT_POISONED;
        return rc;
    }
    if (st == DECODER_BLOCK_OK) {
        c->length = new_length;
        return 0;
    }
    if (!decoder_block_fixed_status_is_known_rejection((uint32_t)st)) {
        c->poisoned = 1;
        c->state = DECODER_BLOCK_FIXED_CLIENT_POISONED;
    }
    return st;
}

static inline int decoder_block_fixed_client_write_kv(struct decoder_block_fixed_client *c,
        unsigned length, const unsigned char *key, int kn, const unsigned char *value, int vn,
        int *status_out) {
    if (!c || !key || !value || length > INT_MAX || kn < 0 || vn < 0) return AEE_EBADPARM;
    if (c->poisoned || !c->open || !c->loaded ||
        c->state != DECODER_BLOCK_FIXED_CLIENT_READY)
        return AEE_EITEMBUSY;
    int st = -1;
    const int rc = qcs_decoder_block_write_kv(c->handle, (int)length, key, kn, value, vn, &st);
    if (status_out) *status_out = st;
    if (rc) {
        c->poisoned = 1;
        c->state = DECODER_BLOCK_FIXED_CLIENT_POISONED;
        return rc;
    }
    if (st == DECODER_BLOCK_OK) {
        c->length = length;
        return 0;
    }
    if (!decoder_block_fixed_status_is_known_rejection((uint32_t)st)) {
        c->poisoned = 1;
        c->state = DECODER_BLOCK_FIXED_CLIENT_POISONED;
    }
    return st;
}

static inline int decoder_block_fixed_client_read_kv(struct decoder_block_fixed_client *c,
        int length, unsigned char *key, int kn, unsigned char *value, int vn) {
    if (!c) return AEE_EBADPARM;
    if (c->poisoned || !c->open || !c->loaded || c->state != DECODER_BLOCK_FIXED_CLIENT_READY)
        return AEE_EITEMBUSY;
    const int rc = decoder_block_fixed_read_kv_call(c->handle, length, key, kn, value, vn);
    if (rc) {
        c->poisoned = 1;
        c->state = DECODER_BLOCK_FIXED_CLIENT_POISONED;
    }
    return rc;
}

static inline enum decoder_block_fixed_call_outcome decoder_block_fixed_client_batch_call(
        struct decoder_block_fixed_client *c, unsigned rows, const float *input, uint16_t *stage,
        uint16_t *output, struct decoder_block_response *reply, int *transport) {
    if (!c) return DECODER_BLOCK_FIXED_CALL_LOCAL_INVALID;
    if (c->poisoned || !c->open || !c->loaded ||
        c->state == DECODER_BLOCK_FIXED_CLIENT_POISONED ||
        c->state == DECODER_BLOCK_FIXED_CLIENT_RELEASE_PENDING ||
        c->state == DECODER_BLOCK_FIXED_CLIENT_CLOSE_UNKNOWN)
        return DECODER_BLOCK_FIXED_CALL_POISONED;
    const enum decoder_block_fixed_call_outcome out = decoder_block_fixed_batch_call_checked(
        c->handle, c->length, rows, input, stage, output, reply, transport);
    if (out == DECODER_BLOCK_FIXED_CALL_OK) {
        c->length += rows;
    } else if (out == DECODER_BLOCK_FIXED_CALL_UNKNOWN || out == DECODER_BLOCK_FIXED_CALL_ENGINE_FAULT) {
        c->poisoned = 1;
        c->state = DECODER_BLOCK_FIXED_CLIENT_POISONED;
    }
    return out;
}

static inline int decoder_block_fixed_client_close_retry(struct decoder_block_fixed_client *c,
                                                         unsigned max_attempts) {
    if (!c) return AEE_EBADPARM;
    if (c->state == DECODER_BLOCK_FIXED_CLIENT_CLOSE_UNKNOWN) {
        // Release already succeeded, raw close was ambiguous: never re-issue release on unknown handle.
        return c->last_close_rc ? c->last_close_rc : AEE_EFAILED;
    }
    if (!c->open) return 0;
    const int rc = decoder_block_fixed_close_retry_call(
        c->handle, max_attempts, &c->last_release_rc, &c->last_release_status, &c->last_close_rc);
    if (!c->last_release_rc && !c->last_release_status) {
        c->loaded = 0;
        if (!c->last_close_rc) {
            c->open = 0;
            c->handle = 0;
            c->length = 0;
            c->poisoned = 0;
            c->state = DECODER_BLOCK_FIXED_CLIENT_CLOSED;
        } else {
            // Raw close failed/ambiguous after release succeeded: mark CLOSE_UNKNOWN, clear open/handle
            // so subsequent calls cannot re-issue release or run on an ambiguous handle.
            c->open = 0;
            c->handle = 0;
            c->poisoned = 1;
            c->state = DECODER_BLOCK_FIXED_CLIENT_CLOSE_UNKNOWN;
        }
    } else {
        // Release failed: handle stays open in RELEASE_PENDING so caller can retry release; block run.
        c->poisoned = 1;
        c->state = DECODER_BLOCK_FIXED_CLIENT_RELEASE_PENDING;
    }
    return rc;
}

static inline int decoder_block_fixed_call(remote_handle64 handle, unsigned length, const float *input,
                                           uint16_t *stage, uint16_t *output,
                                           struct decoder_block_response *reply, int *transport) {
    return decoder_block_fixed_batch_call(handle, length, 1, input, stage, output, reply, transport);
}
#endif
