#include "decoder_block.h"
#include "fixed_block.h"
#include "qcs_decoder_block.h"
#include <AEEStdErr.h>
#include <HAP_power.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef DECODER_BLOCK_PROFILE
#include "fixed_profile.h"
uint64_t fixed_ticks[FIXED_SEGMENT_COUNT], fixed_mark;
#endif

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "lifecycle:%d: %s\n", __LINE__, #x); abort(); } } while (0)
struct fixed_block { unsigned length; };
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cond = PTHREAD_COND_INITIALIZER;
static int hold_run, entered, release_run, create_error, create_retain_pending, block_cleanup_error;
static int begin_error, reset_error, destroy_error, block_busy;
static unsigned creates, frees, votes, resets, destroys;
static char events[128];
static unsigned nevents;
#ifdef FIXED_SESSION_TEST_THREAD
uintptr_t fixed_session_test_thread(void) { return (uintptr_t)pthread_self(); }
#endif
static void event(char c) { CHECK(nevents < sizeof(events)); events[nevents++] = c; }

int fixed_block_create(const void *w, size_t wn, const void *p, size_t pn, struct fixed_block **b) {
    (void)w; (void)wn; (void)p; (void)pn;
    if (create_error) {
        if (create_retain_pending) {
            *b = calloc(1, sizeof(**b)); CHECK(*b); ++creates; event('B');
        } else {
            *b = NULL;
        }
        return create_error;
    }
    *b = calloc(1, sizeof(**b)); CHECK(*b); ++creates; event('B'); return 0;
}
int fixed_block_destroy(struct fixed_block *b) {
    if (!b) return 0;
    if (block_busy || block_cleanup_error) return -1;
    free(b); ++frees; event('b'); return 0;
}
int fixed_block_busy(const struct fixed_block *b) { return b && block_busy; }
int fixed_block_cleanup_pending(const struct fixed_block *b) { return b && block_cleanup_error; }
size_t fixed_block_vtcm_bytes(const struct fixed_block *b) { (void)b; return 0; }
int fixed_block_run(struct fixed_block *b, unsigned expected, unsigned rows, const float *x, uint16_t *y) {
    (void)x;
    pthread_mutex_lock(&lock);
    if (hold_run) {
        entered = 1; pthread_cond_broadcast(&cond);
        while (!release_run) pthread_cond_wait(&cond, &lock);
    }
    pthread_mutex_unlock(&lock);
    if (expected != b->length) return DECODER_BLOCK_ARGUMENT;
    y[0] = 123; b->length += rows; return 0;
}
int fixed_block_truncate(struct fixed_block *b, unsigned length) { b->length = length; return 0; }
unsigned fixed_block_length(const struct fixed_block *b) { return b->length; }
void fixed_block_read_kv(const struct fixed_block *b, uint16_t *k, uint16_t *v) { (void)b; k[0] = 1; v[0] = 2; }
int fixed_block_write_kv(struct fixed_block *b, unsigned length, const uint16_t *k, const uint16_t *v) {
    (void)k; (void)v; b->length = length; return 0;
}
int HAP_power_set(void *context, HAP_power_request_t *request) {
    CHECK(context && request->type == HAP_power_set_DCVS_v3);
    if (request->dcvs_v3.dcvs_enable) { ++resets; event('r'); return reset_error; }
    ++votes; event('V'); return begin_error;
}
int HAP_power_destroy_client(void *context) { CHECK(context); ++destroys; event('d'); return destroy_error; }

static remote_handle64 open_session(void) {
    remote_handle64 h = 0; CHECK(qcs_decoder_block_open("", &h) == 0 && h); return h;
}
static int load_session(remote_handle64 h) {
    const unsigned char byte = 0; int status = -1;
    CHECK(qcs_decoder_block_load(h, &byte, DECODER_BLOCK_WEIGHT_BYTES, &byte, 1, &status) == 0);
    return status;
}
static int run_session(remote_handle64 h) {
    float x[896] = {0}; uint16_t y[896] = {0}; struct decoder_block_response r;
    return qcs_decoder_block_run(h, 0, 1, (unsigned char *)x, sizeof(x), (unsigned char *)y,
                                sizeof(y), (unsigned char *)&r, sizeof(r));
}
static void *run_thread(void *p) {
    CHECK(run_session(*(remote_handle64 *)p) ==
#ifdef FIXED_SESSION_TEST_THREAD
          (int)AEE_EBADSTATE
#else
          0
#endif
    );
#ifdef FIXED_SESSION_TEST_THREAD
    int status = -111;
    CHECK(qcs_decoder_block_release(*(remote_handle64 *)p, &status) == (int)AEE_EBADSTATE);
    CHECK(status == -111);
    CHECK(qcs_decoder_block_close(*(remote_handle64 *)p) == (int)AEE_EBADSTATE);
#endif
    return NULL;
}

#ifdef FIXED_SESSION_TEST_THREAD
static void *close_unbound_thread(void *p) {
    CHECK(qcs_decoder_block_close(*(remote_handle64 *)p) == 0);
    return NULL;
}
#endif

static void overlap_and_stale_handles(void) {
#ifdef FIXED_SESSION_TEST_THREAD
    remote_handle64 h = open_session(); CHECK(load_session(h) == 0);
    pthread_t t; CHECK(!pthread_create(&t, NULL, run_thread, &h));
    CHECK(!pthread_join(t, NULL));
    CHECK(run_session(h) == 0); CHECK(qcs_decoder_block_close(h) == 0);

    // Failed load that acquires neither block nor vote must not trap owner_bound (R8-P1-03).
    remote_handle64 h_fail = open_session();
    create_error = DECODER_BLOCK_RESOURCE;
    CHECK(load_session(h_fail) == DECODER_BLOCK_RESOURCE);
    create_error = 0;
    CHECK(!pthread_create(&t, NULL, close_unbound_thread, &h_fail));
    CHECK(!pthread_join(t, NULL));
#else
    remote_handle64 h = open_session(), other = open_session();
    CHECK(load_session(h) == 0 && load_session(other) == 0);
    hold_run = 1; entered = release_run = 0;
    pthread_t t; CHECK(!pthread_create(&t, NULL, run_thread, &h));
    pthread_mutex_lock(&lock);
    while (!entered) pthread_cond_wait(&cond, &lock);
    pthread_mutex_unlock(&lock);
    unsigned old_frees = frees, old_resets = resets;
    int status = -1; uint16_t k[128] = {0}, v[128] = {0};
    CHECK(qcs_decoder_block_release(h, &status) == (int)AEE_EITEMBUSY && status == -1);
    CHECK(qcs_decoder_block_close(h) == (int)AEE_EITEMBUSY);
    CHECK(qcs_decoder_block_truncate(h, 0, &status) == (int)AEE_EITEMBUSY);
    CHECK(qcs_decoder_block_read_kv(h, 1, (unsigned char *)k, sizeof(k), (unsigned char *)v, sizeof(v)) == (int)AEE_EITEMBUSY);
    CHECK(qcs_decoder_block_write_kv(h, 1, (unsigned char *)k, sizeof(k), (unsigned char *)v, sizeof(v), &status) == (int)AEE_EITEMBUSY);
    CHECK(run_session(h) == (int)AEE_EITEMBUSY);
#ifdef DECODER_BLOCK_PROFILE
    CHECK(run_session(other) == (int)AEE_EITEMBUSY);
#endif
    CHECK(frees == old_frees && resets == old_resets && !k[0] && !v[0]);
    CHECK(qcs_decoder_block_truncate(other, 0, &status) == 0 && status == 0);
    CHECK(qcs_decoder_block_close(other) == 0);
    pthread_mutex_lock(&lock); release_run = 1; pthread_cond_broadcast(&cond); pthread_mutex_unlock(&lock);
    CHECK(!pthread_join(t, NULL)); hold_run = 0;
    CHECK(qcs_decoder_block_close(h) == 0);
    CHECK(qcs_decoder_block_close(h) == (int)AEE_EBADPARM && run_session(h) == (int)AEE_EBADPARM);
    other = open_session(); CHECK(other != h); CHECK(qcs_decoder_block_close(other) == 0);
#endif
}

static void vote_failures(void) {
    remote_handle64 h = open_session();
    begin_error = -71; reset_error = -72; destroy_error = -73;
    unsigned old_frees = frees;
    CHECK(load_session(h) == DECODER_BLOCK_RESOURCE && frees == old_frees);
    CHECK(load_session(h) == DECODER_BLOCK_RESOURCE && frees == old_frees);
    CHECK(qcs_decoder_block_close(h) == -72 && frees == old_frees);
    reset_error = begin_error = destroy_error = 0;
    CHECK(qcs_decoder_block_close(h) == 0 && frees == old_frees + 1);

    h = open_session(); begin_error = -71;
    CHECK(load_session(h) == DECODER_BLOCK_RESOURCE);
    begin_error = 0; CHECK(load_session(h) == 0);
    reset_error = -72; destroy_error = 0;
    CHECK(qcs_decoder_block_close(h) == 0); // successful destroy proves release
    reset_error = 0;

    h = open_session(); CHECK(load_session(h) == 0);
    destroy_error = AEE_EUNSUPPORTEDAPI;
    CHECK(qcs_decoder_block_close(h) == 0); // successful reset, unsupported destroy
    h = open_session(); CHECK(load_session(h) == 0);
    reset_error = -72; old_frees = frees;
    CHECK(qcs_decoder_block_close(h) == -72 && frees == old_frees);
    reset_error = 0; CHECK(qcs_decoder_block_close(h) == 0);
    destroy_error = 0;

    h = open_session(); CHECK(load_session(h) == 0);
    destroy_error = -73; old_frees = frees;
    CHECK(qcs_decoder_block_close(h) == -73 && frees == old_frees);
    destroy_error = 0; CHECK(qcs_decoder_block_close(h) == 0);

    h = open_session(); CHECK(load_session(h) == 0);
    block_busy = 1; old_frees = frees;
    const unsigned old_resets = resets;
    CHECK(qcs_decoder_block_close(h) == (int)AEE_EITEMBUSY && frees == old_frees);
    CHECK(resets == old_resets);
    CHECK(run_session(h) == (int)AEE_EITEMBUSY);
    block_busy = 0; CHECK(qcs_decoder_block_close(h) == 0);

    h = open_session(); CHECK(load_session(h) == 0);
    reset_error = -72; destroy_error = -73; old_frees = frees;
    int status = 0;
    CHECK(qcs_decoder_block_release(h, &status) == 0 && status == -72 && frees == old_frees);
    CHECK(run_session(h) == (int)AEE_EITEMBUSY);
    reset_error = destroy_error = 0;
    CHECK(qcs_decoder_block_release(h, &status) == 0 && status == 0 && frees == old_frees + 1);
    CHECK(qcs_decoder_block_release(h, &status) == 0 && status == 0);
    CHECK(qcs_decoder_block_close(h) == 0);
}

static void release_contract(void) {
    remote_handle64 h = open_session(); CHECK(load_session(h) == 0);
    unsigned old_frees = frees, old_resets = resets, old_destroys = destroys;
    int status = -111;
    nevents = 0;
    CHECK(qcs_decoder_block_release(h, NULL) == (int)AEE_EBADPARM);
    block_busy = 1;
    CHECK(qcs_decoder_block_release(h, &status) == 0 && status == (int)AEE_EITEMBUSY);
    CHECK(frees == old_frees && resets == old_resets && destroys == old_destroys && !nevents);
    CHECK(run_session(h) == (int)AEE_EITEMBUSY);
    block_busy = 0;
    CHECK(qcs_decoder_block_release(h, &status) == 0 && status == 0);
    CHECK(frees == old_frees + 1 && nevents == 3 && !memcmp(events, "rdb", 3));
    CHECK(qcs_decoder_block_release(h, &status) == 0 && status == 0 && nevents == 3);
    CHECK(qcs_decoder_block_close(h) == 0 && nevents == 3);
    CHECK(qcs_decoder_block_release(h, &status) == (int)AEE_EBADPARM);

    h = open_session(); CHECK(load_session(h) == 0);
    old_frees = frees;
    reset_error = -72; destroy_error = AEE_EUNSUPPORTEDAPI;
    CHECK(qcs_decoder_block_release(h, &status) == 0 && status == -72 && frees == old_frees);
    CHECK(qcs_decoder_block_release(h, &status) == 0 && status == -72 && frees == old_frees);
    CHECK(run_session(h) == (int)AEE_EITEMBUSY);
    reset_error = 0;
    CHECK(qcs_decoder_block_release(h, &status) == 0 && status == 0 && frees == old_frees + 1);
    CHECK(qcs_decoder_block_close(h) == 0);

    destroy_error = 0;
    h = open_session(); CHECK(load_session(h) == 0);
    old_frees = frees; destroy_error = -73;
    CHECK(qcs_decoder_block_release(h, &status) == 0 && status == -73 && frees == old_frees);
    CHECK(run_session(h) == (int)AEE_EITEMBUSY);
    destroy_error = 0;
    CHECK(qcs_decoder_block_release(h, &status) == 0 && status == 0 && frees == old_frees + 1);
    CHECK(qcs_decoder_block_close(h) == 0);

    h = open_session(); CHECK(load_session(h) == 0);
    reset_error = -72;
    CHECK(qcs_decoder_block_release(h, &status) == 0 && status == 0);
    CHECK(qcs_decoder_block_close(h) == 0);
    reset_error = 0;

    // R13-P1-01: Constructor failure + cleanup failure retains CLEANUP_PENDING block on session,
    // blocks data plane and second load until retry cleanup succeeds.
    h = open_session();
    old_frees = frees;
    const unsigned old_creates = creates;
    create_error = DECODER_BLOCK_RESOURCE;
    create_retain_pending = 1;
    block_cleanup_error = 1;
    CHECK(load_session(h) == DECODER_BLOCK_RESOURCE && creates == old_creates + 1 && frees == old_frees);
    float x[896] = {0}; uint16_t y[896] = {0}; struct decoder_block_response r;
    CHECK(qcs_decoder_block_run(h, 0, 1, (unsigned char *)x, sizeof(x), (unsigned char *)y,
                                sizeof(y), (unsigned char *)&r, sizeof(r)) == 0 &&
          r.status == DECODER_BLOCK_ARGUMENT);
    CHECK(load_session(h) == DECODER_BLOCK_RESOURCE && creates == old_creates + 1 && frees == old_frees);
    create_error = 0;
    create_retain_pending = 0;
    CHECK(load_session(h) == DECODER_BLOCK_RESOURCE && creates == old_creates + 1 && frees == old_frees);
    CHECK(qcs_decoder_block_close(h) == (int)AEE_EITEMBUSY && frees == old_frees);
    block_cleanup_error = 0;
    CHECK(qcs_decoder_block_close(h) == 0 && frees == old_frees + 1);
}

int main(int argc, char **argv) {
    CHECK(argc == 1 || argc == 2);
    remote_handle64 h = open_session();
    CHECK(votes == 0); CHECK(load_session(h) == 0); CHECK(qcs_decoder_block_close(h) == 0);
    CHECK(nevents == 5 && !memcmp(events, "BVrdb", 5));
    nevents = 0; overlap_and_stale_handles(); nevents = 0; vote_failures();
    nevents = 0; release_contract();
    CHECK(creates == frees);
    printf("FIXED_LIFECYCLE PASS blocks=%u votes=%u resets=%u destroys=%u\n", creates, votes, resets, destroys);
    if (argc == 2) {
        FILE *report = fopen(argv[1], "wb"); CHECK(report);
        const int written = fprintf(report,
            "FIXED_LIFECYCLE PASS groups=4 blocks=%u frees=%u votes=%u resets=%u destroys=%u "
            "release_retry=1 busy_preflight=1 release_order=1 unsupported_destroy=1 hap_stub=1 owner=%d qurt=%d\n",
            creates, frees, votes, resets, destroys,
#ifdef FIXED_SESSION_TEST_THREAD
            1,
#else
            0,
#endif
#ifdef FIXED_THREADS
            1
#else
            0
#endif
        );
        const int closed = fclose(report);
        CHECK(written > 0 && closed == 0);
    }
    return 0;
}
