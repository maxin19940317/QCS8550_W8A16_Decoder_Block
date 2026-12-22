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
#ifdef FIXED_THREADS
#include <qurt.h>
#endif
#if defined(DECODER_BLOCK_FIXED_PERF_BURST) && defined(DECODER_BLOCK_DSP_CORNER)
#error "DECODER_BLOCK_FIXED_PERF_BURST and DECODER_BLOCK_DSP_CORNER are mutually exclusive"
#endif
#if defined(DECODER_BLOCK_FIXED_PERF_BURST) || defined(DECODER_BLOCK_DSP_CORNER) || defined(DECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS)
#include <HAP_power.h>
#endif
#ifdef DECODER_BLOCK_PROFILE
#include <HAP_perf.h>
_Static_assert((int)FIXED_SEGMENT_COUNT <= (int)DECODER_BLOCK_SEGMENTS, "response has too few tick slots");
uint64_t fixed_ticks_now(void) { return HAP_perf_get_qtimer_count(); }
#endif
#ifdef DECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS
#include <HAP_compute_res.h>
#include <qurt.h>
#include <qurt_thread_context.h>
#endif

enum { MAX_PROFILE_BYTES = 1 << 20, KV_ROW_BYTES = DECODER_BLOCK_KV * 2 };

struct session {
    struct fixed_block *block;
    struct session *next;
    remote_handle64 id;
    int busy, loaded, closing;
    uintptr_t owner_thread;
    int owner_bound;
#if defined(DECODER_BLOCK_FIXED_PERF_BURST) || defined(DECODER_BLOCK_DSP_CORNER)
    enum { VOTE_NONE, VOTE_ACTIVE, VOTE_CLEANUP_FAILED } vote_state;
    int vote_reset_rc, vote_destroy_rc;
#endif
};

// Registry access never spans a kernel/HAP call. Handles are IDs, not freed pointers.
static struct session *sessions;
static remote_handle64 next_session_id = 1;
static unsigned registry_lock;
#ifdef DECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS
static __attribute__((noinline)) void runtime_vtcm_sample(const struct fixed_block *block,
                                                          struct decoder_fixed_runtime_sample *sample) {
    const size_t plan_bytes = fixed_block_vtcm_bytes(block);
    sample->vtcm_plan_bytes = plan_bytes > UINT32_MAX ? UINT32_MAX : (uint32_t)plan_bytes;
    unsigned int total_bytes = 0, avail_bytes = 0;
    compute_res_vtcm_page_t total_layout, avail_layout;
    memset(&total_layout, 0, sizeof(total_layout));
    memset(&avail_layout, 0, sizeof(avail_layout));
    sample->vtcm_query_rc = HAP_compute_res_query_VTCM(0, &total_bytes, &total_layout,
                                                       &avail_bytes, &avail_layout);
    sample->vtcm_total_bytes = sample->vtcm_query_rc ? 0 : total_bytes;
    sample->vtcm_avail_bytes = sample->vtcm_query_rc ? 0 : avail_bytes;
}

static void runtime_power_sample(const struct fixed_block *block,
                                 struct decoder_fixed_runtime_sample *sample) {
    HAP_power_response_t power = {.type = HAP_power_get_clk_Freq};
    sample->q6_rc = HAP_power_get(NULL, &power);
    sample->q6_hz = sample->q6_rc ? 0 : power.clkFreqHz;
    memset(&power, 0, sizeof(power)); power.type = HAP_power_get_hmx_core_clk_Freq;
    sample->hmx_rc = HAP_power_get(NULL, &power);
    sample->hmx_hz = sample->hmx_rc ? 0 : power.clkFreqHz;
    memset(&power, 0, sizeof(power)); power.type = HAP_power_get_dcvsEnabled;
    sample->dcvs_rc = HAP_power_get(NULL, &power);
    sample->dcvs_enabled = sample->dcvs_rc ? 0 : power.dcvsEnabled;
    unsigned int stack_base = 0, stack_size = 0;
    sample->stack_base_rc = qurt_thread_context_get_stack_base(qurt_thread_get_id(), &stack_base);
    sample->stack_size_rc = qurt_thread_context_get_stack_size(qurt_thread_get_id(), &stack_size);
    sample->stack_base = sample->stack_base_rc ? 0 : stack_base;
    sample->stack_size = sample->stack_size_rc ? 0 : stack_size;
    qurt_thread_attr_t attr;
    memset(&attr, 0, sizeof attr);
    sample->attr_rc = qurt_thread_attr_get(qurt_thread_get_id(), &attr);
    sample->attr_stack_addr = sample->attr_rc ? 0 : (uint32_t)(uintptr_t)attr.stack_addr;
    sample->attr_stack_size = sample->attr_rc ? 0 : attr.stack_size;
    runtime_vtcm_sample(block, sample);
}
#endif
#ifdef DECODER_BLOCK_PROFILE
static unsigned profile_owner;
#endif

static void registry_enter(void) {
    while (__atomic_exchange_n(&registry_lock, 1, __ATOMIC_ACQUIRE)) { }
}

static void registry_leave(void) {
    __atomic_store_n(&registry_lock, 0, __ATOMIC_RELEASE);
}

static uintptr_t session_thread(void) {
#ifdef FIXED_THREADS
    return (uintptr_t)qurt_thread_get_id();
#elif defined(FIXED_SESSION_TEST_THREAD)
    extern uintptr_t fixed_session_test_thread(void);
    return fixed_session_test_thread();
#else
    return 0;
#endif
}

static int session_acquire(remote_handle64 handle, struct session **out) {
    *out = NULL;
    const uintptr_t thread = session_thread();
    registry_enter();
    struct session *s = sessions;
    while (s && s->id != handle) s = s->next;
    // The persistent HMX lock belongs to the DSP thread that loaded the block.
    const int rc = !s ? AEE_EBADPARM : s->busy ? AEE_EITEMBUSY :
        s->owner_bound && s->owner_thread != thread ? AEE_EBADSTATE : AEE_SUCCESS;
    if (!rc) { s->busy = 1; *out = s; }
    registry_leave();
    return rc;
}

static void session_release(struct session *s) {
    registry_enter();
    s->busy = 0;
    registry_leave();
}

#if defined(DECODER_BLOCK_FIXED_PERF_BURST) || defined(DECODER_BLOCK_DSP_CORNER)
#ifndef DECODER_BLOCK_DSP_CORNER
#define FIXED_VOTE_CORNER HAP_DCVS_VCORNER_MAX
#else
#define FIXED_VOTE_CORNER DECODER_BLOCK_DSP_CORNER
#endif
static int performance_vote_end(struct session *s) {
    HAP_power_request_t request;
    HAP_power_set_dcvs_v3_init(&request);
    s->vote_reset_rc = HAP_power_set(s, &request);
    s->vote_destroy_rc = HAP_power_destroy(s);
    // Successful destroy establishes release even if the preceding reset failed.
    // Unsupported destroy is tolerated only after a confirmed neutralizing reset.
    if (!s->vote_destroy_rc ||
        (!s->vote_reset_rc && s->vote_destroy_rc == (int)AEE_EUNSUPPORTEDAPI)) {
        s->vote_state = VOTE_NONE;
        return 0;
    }
    s->vote_state = VOTE_CLEANUP_FAILED;
    return s->vote_reset_rc ? s->vote_reset_rc : s->vote_destroy_rc;
}

static int performance_vote_begin(struct session *s) {
    HAP_power_request_t request;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_DCVS_v3;
    HAP_power_dcvs_v3_payload *dcvs = &request.dcvs_v3;
    dcvs->set_dcvs_enable = TRUE;
    dcvs->dcvs_enable = FALSE;
    dcvs->dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    dcvs->set_latency = TRUE;
    dcvs->latency = 40;
    dcvs->set_core_params = TRUE;
    dcvs->core_params.target_corner = FIXED_VOTE_CORNER;
    dcvs->core_params.min_corner = FIXED_VOTE_CORNER;
    dcvs->core_params.max_corner = FIXED_VOTE_CORNER;
    dcvs->set_bus_params = TRUE;
    dcvs->bus_params.target_corner = FIXED_VOTE_CORNER;
    dcvs->bus_params.min_corner = FIXED_VOTE_CORNER;
    dcvs->bus_params.max_corner = FIXED_VOTE_CORNER;
    s->vote_state = VOTE_CLEANUP_FAILED;
    const int rc = HAP_power_set(s, &request);
    if (!rc) { s->vote_state = VOTE_ACTIVE; return 0; }
    const int cleanup_rc = performance_vote_end(s);
    return cleanup_rc ? cleanup_rc : rc;
}
#endif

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
    if (!handle) return AEE_EBADPARM;
    *handle = 0;
    struct session *s = calloc(1, sizeof(*s));
    if (!s) return AEE_ENOMEMORY;
    registry_enter();
    if (!next_session_id) {
        registry_leave();
        free(s);
        return AEE_ENOMEMORY;
    }
    s->id = next_session_id++;
    s->next = sessions;
    sessions = s;
    *handle = s->id;
    registry_leave();
    return AEE_SUCCESS;
}

static int session_teardown(struct session *s) {
    s->closing = 1;
    if (fixed_block_busy(s->block)) return AEE_EITEMBUSY;
#if defined(DECODER_BLOCK_FIXED_PERF_BURST) || defined(DECODER_BLOCK_DSP_CORNER)
    if (s->vote_state != VOTE_NONE) {
        const int rc = performance_vote_end(s);
        if (rc) return rc;
    }
#endif
    if (fixed_block_destroy(s->block)) return AEE_EITEMBUSY;
    s->block = NULL;
    s->loaded = 0;
    s->owner_bound = 0;
    s->owner_thread = 0;
    return 0;
}

int qcs_decoder_block_release(remote_handle64 handle, int *status) {
    if (!status) return AEE_EBADPARM;
    struct session *s;
    const int rc = session_acquire(handle, &s);
    if (rc) return rc;
    *status = session_teardown(s);
    session_release(s);
    return AEE_SUCCESS;
}

int qcs_decoder_block_close(remote_handle64 handle) {
    struct session *s;
    const int owner_rc = session_acquire(handle, &s);
    if (owner_rc) return owner_rc;
    const int rc = session_teardown(s);
    if (rc) { session_release(s); return rc; }
    registry_enter();
    struct session **link = &sessions;
    while (*link != s) link = &(*link)->next;
    *link = s->next;
    registry_leave();
    free(s);
    return AEE_SUCCESS;
}

// `constants` is the encoding profile of the session.
int qcs_decoder_block_load(remote_handle64 handle, const unsigned char *weight, int wn,
                           const unsigned char *constants, int cn, int *status) {
    if (!status) return AEE_EBADPARM;
    *status = DECODER_BLOCK_ARGUMENT;
    struct session *s;
    const int owner_rc = session_acquire(handle, &s);
    if (owner_rc) return owner_rc;
    if (s->closing) { session_release(s); return AEE_EITEMBUSY; }
#if defined(DECODER_BLOCK_FIXED_PERF_BURST) || defined(DECODER_BLOCK_DSP_CORNER)
    if (!s->loaded && s->vote_state != VOTE_NONE && performance_vote_end(s)) {
        *status = DECODER_BLOCK_RESOURCE;
        session_release(s);
        return AEE_SUCCESS;
    }
#endif
    if (!s->loaded && s->block) {
        if (fixed_block_destroy(s->block)) {
            *status = DECODER_BLOCK_RESOURCE;
            session_release(s);
            return AEE_SUCCESS;
        }
        s->block = NULL;
    }
    if (s->loaded || !weight || !constants || wn != DECODER_BLOCK_WEIGHT_BYTES || cn <= 0 || cn > MAX_PROFILE_BYTES) {
        session_release(s);
        return AEE_SUCCESS;
    }
    s->owner_thread = session_thread();
    s->owner_bound = 1;
    *status = fixed_block_create(weight, (size_t)wn, constants, (size_t)cn, &s->block);
#if defined(DECODER_BLOCK_FIXED_PERF_BURST) || defined(DECODER_BLOCK_DSP_CORNER)
    if (*status == DECODER_BLOCK_OK && performance_vote_begin(s)) {
        if (s->vote_state == VOTE_NONE && !fixed_block_destroy(s->block)) s->block = NULL;
        *status = DECODER_BLOCK_RESOURCE;
    }
#endif
    s->loaded = *status == DECODER_BLOCK_OK;
    if (!s->loaded && !s->block
#if defined(DECODER_BLOCK_FIXED_PERF_BURST) || defined(DECODER_BLOCK_DSP_CORNER)
        && s->vote_state == VOTE_NONE
#endif
    ) {
        s->owner_bound = 0;
        s->owner_thread = 0;
    }
    session_release(s);
    return AEE_SUCCESS;
}

int qcs_decoder_block_run(remote_handle64 handle, int expected, int rows, const unsigned char *hidden, int hidden_n,
                          unsigned char *y, int y_n, unsigned char *response, int response_n) {
    if (!response || response_n != sizeof(struct decoder_block_response)) return AEE_EBADPARM;
    struct session *s;
    const int owner_rc = session_acquire(handle, &s);
    if (owner_rc) return owner_rc;
    if (s->closing) { session_release(s); return AEE_EITEMBUSY; }
#ifdef DECODER_BLOCK_PROFILE
    // Diagnostic tick storage is global: independent sessions may not profile concurrently.
    if (__atomic_exchange_n(&profile_owner, 1, __ATOMIC_ACQUIRE)) {
        session_release(s);
        return AEE_EITEMBUSY;
    }
#endif
    struct decoder_block_response reply = {.magic = DECODER_BLOCK_MAGIC, .version = DECODER_BLOCK_VERSION,
                                           .status = DECODER_BLOCK_ARGUMENT};
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
    memset(fixed_rms_diagnostics, 0, sizeof(fixed_rms_diagnostics));
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
    memset(fixed_swiglu_diagnostics, 0, sizeof(fixed_swiglu_diagnostics));
#endif
    if (s->loaded && s->block) {
        if (hidden && y && expected >= 0 && fixed_shape(rows, hidden_n, y_n) && !((uintptr_t)hidden & 3) &&
            !((uintptr_t)y & 1)) {
#ifdef DECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS
            runtime_power_sample(s->block, &reply.runtime[0]);
            reply.runtime[0].qtimer = HAP_perf_get_qtimer_count();
            reply.runtime[0].pcycles = HAP_perf_get_pcycles();
#endif
            reply.status = fixed_block_run(s->block, (unsigned)expected, (unsigned)rows, (const float *)hidden,
                                           (uint16_t *)y);
#ifdef DECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS
            reply.runtime[1].pcycles = HAP_perf_get_pcycles();
            reply.runtime[1].qtimer = HAP_perf_get_qtimer_count();
            runtime_power_sample(s->block, &reply.runtime[1]);
#endif
            if (reply.status == DECODER_BLOCK_OK) {
                reply.backend = DECODER_BLOCK_FIXED;
                reply.workers = DECODER_BLOCK_FIXED_WORKERS;
#ifdef DECODER_BLOCK_PROFILE
                memcpy(reply.ticks, fixed_ticks, sizeof(fixed_ticks));
#ifdef DECODER_BLOCK_FIXED_T512_MEMORY_TRACE
                if (rows == DECODER_BLOCK_BATCH) reply.memory = fixed_memory_trace;
#endif
#endif
            }
        }
        reply.length = fixed_block_length(s->block);
    }
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
    memcpy(reply.swiglu, fixed_swiglu_diagnostics, sizeof(reply.swiglu));
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
    memcpy(reply.rms, fixed_rms_diagnostics, sizeof(reply.rms));
#endif
    memcpy(response, &reply, sizeof(reply));
#ifdef DECODER_BLOCK_PROFILE
    __atomic_store_n(&profile_owner, 0, __ATOMIC_RELEASE);
#endif
    session_release(s);
    return AEE_SUCCESS;
}

int qcs_decoder_block_truncate(remote_handle64 handle, int length, int *status) {
    if (!status) return AEE_EBADPARM;
    struct session *s;
    const int rc = session_acquire(handle, &s);
    if (rc) return rc;
    *status = !s->closing && s->loaded && s->block && length >= 0 ? fixed_block_truncate(s->block, length) : DECODER_BLOCK_ARGUMENT;
    session_release(s);
    return AEE_SUCCESS;
}

int qcs_decoder_block_read_kv(remote_handle64 handle, int length, unsigned char *key, int kn, unsigned char *value,
                              int vn) {
    struct session *s;
    const int rc = session_acquire(handle, &s);
    if (rc) return rc;
    if (s->closing || !s->loaded || !s->block || !key || !value || length <= 0 || length > DECODER_BLOCK_CAPACITY ||
        (unsigned)length != fixed_block_length(s->block) || kn != length * KV_ROW_BYTES || vn != kn ||
        (((uintptr_t)key | (uintptr_t)value) & 1))
        { session_release(s); return AEE_EBADPARM; }
    fixed_block_read_kv(s->block, (uint16_t *)key, (uint16_t *)value);
    session_release(s);
    return AEE_SUCCESS;
}

int qcs_decoder_block_read_dump(remote_handle64 handle, unsigned char *dump, int dump_n) {
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) || defined(DECODER_BLOCK_FIXED_NEXT_DUMP)
    struct session *s;
    const int rc = session_acquire(handle, &s);
    if (rc) return rc;
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
#define ACTIVE_DUMP_CODES FIXED_NEXT_DUMP_CODES
#else
#define ACTIVE_DUMP_CODES FIXED_T512_DUMP_CODES
#endif
    if (s->closing || !s->loaded || !s->block || !dump || dump_n != (int)(ACTIVE_DUMP_CODES * sizeof(uint16_t)) ||
        ((uintptr_t)dump & 1)) { session_release(s); return AEE_EBADPARM; }
    const int result = fixed_block_read_dump(s->block, (uint16_t *)dump, ACTIVE_DUMP_CODES) ? AEE_EBADPARM : AEE_SUCCESS;
#undef ACTIVE_DUMP_CODES
    session_release(s);
    return result;
#else
    (void)handle; (void)dump; (void)dump_n;
    return AEE_EBADPARM;
#endif
}

int qcs_decoder_block_write_kv(remote_handle64 handle, int length, const unsigned char *key, int kn,
                               const unsigned char *value, int vn, int *status) {
    if (!status) return AEE_EBADPARM;
    *status = DECODER_BLOCK_ARGUMENT;
    struct session *s;
    const int rc = session_acquire(handle, &s);
    if (rc) return rc;
    if (s->closing || !s->loaded || !s->block || !key || !value || length < 0 || length > DECODER_BLOCK_CAPACITY || kn != length * KV_ROW_BYTES || vn != kn ||
        (((uintptr_t)key | (uintptr_t)value) & 1)) {
        session_release(s);
        return AEE_SUCCESS;
    }
    *status = fixed_block_write_kv(s->block, length, (const uint16_t *)key, (const uint16_t *)value);
    session_release(s);
    return AEE_SUCCESS;
}
