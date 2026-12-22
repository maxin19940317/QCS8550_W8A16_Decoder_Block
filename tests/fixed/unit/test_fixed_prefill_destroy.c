#include "../../../src/fixed/dsp/fixed_prefill.c"
#include <stdio.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "destroy check failed line=%d: %s\n", __LINE__, #c); exit(1); } } while (0)
static int busy, hmx_undrained, hmx_cleanup_fail, hmx_lock_fail, destroys, hmx_destroys, hmx_prepares;
static int32_t stub_sums[4864];

#ifndef FIXED_PREFILL_DESTROY_LIVE_POOL
int fixed_projector_busy(const struct fixed_projector *p) { return p && busy; }
int fixed_projector_destroy(struct fixed_projector *p) {
    CHECK(p != NULL);
    ++destroys;
    return busy ? -1 : 0;
}
int fixed_projector_create(struct fixed_projector **out) {
    *out = (struct fixed_projector *)(uintptr_t)1;
    return 0;
}
#endif
int fixed_prefill_hmx_create(const int8_t *const weights[FIXED_PREFILL_OPS],
                             const int widths[FIXED_PREFILL_OPS],
                             const int outputs[FIXED_PREFILL_OPS], size_t ops,
                             struct fixed_prefill_hmx **out) {
    (void)weights; (void)widths; (void)outputs; (void)ops;
    *out = (struct fixed_prefill_hmx *)(uintptr_t)2;
    return 0;
}
int fixed_prefill_hmx_lock(struct fixed_prefill_hmx *p) {
    CHECK(p != NULL);
    return hmx_lock_fail ? -1 : 0;
}
const int32_t *fixed_prefill_hmx_row_sums(const struct fixed_prefill_hmx *p, int op) {
    (void)p; (void)op;
    return stub_sums;
}
int fixed_prefill_hmx_cleanup_pending(const struct fixed_prefill_hmx *p) {
    return p != NULL && hmx_cleanup_fail > 0;
}
size_t fixed_prefill_hmx_vtcm_bytes(const struct fixed_prefill_hmx *p) {
    (void)p;
    return 0;
}
int fixed_prefill_hmx_prepare_destroy(struct fixed_prefill_hmx *p) {
    CHECK(p != NULL);
    ++hmx_prepares;
    return hmx_undrained ? -1 : 0;
}
int fixed_prefill_hmx_faulted(const struct fixed_prefill_hmx *p) {
    return p && (hmx_undrained || hmx_cleanup_fail > 0);
}
int fixed_prefill_hmx_destroy(struct fixed_prefill_hmx *p) {
    CHECK(p != NULL && !busy && !hmx_undrained);
#ifndef FIXED_PREFILL_DESTROY_LIVE_POOL
    if (destroys) CHECK(destroys == 1);
#endif
    CHECK(fixed_prefill_live_allocations() >= 1);
    if (hmx_cleanup_fail > 0) return -1;
    ++hmx_destroys;
    return 0;
}

int main(void) {
    CHECK(fixed_prefill_destroy(NULL) == 0);
    CHECK(fixed_prefill_busy(NULL) == 0);
    fixed_prefill_test_reset();
    struct fixed_prefill *p = allocate_aligned(1, sizeof(*p));
    CHECK(p != NULL);
    memset(p, 0, sizeof(*p));
    p->lifecycle = FIXED_PREFILL_READY;
    p->hidden = allocate_aligned(64, sizeof(uint16_t));
    p->rms = allocate_aligned(64, sizeof(uint16_t));
    CHECK(p->hidden && p->rms);
    p->projector = (struct fixed_projector *)(uintptr_t)1;
    p->hmx = (struct fixed_prefill_hmx *)(uintptr_t)2;
#ifdef FIXED_PREFILL_DESTROY_LIVE_POOL
    CHECK(fixed_projector_create(&p->projector) == 0);
    struct fixed_projector *pool = p->projector;
    struct proj_pipeline_ctx pipe;
    memset(&pipe, 0, sizeof(pipe));
    CHECK(fixed_pool_bg_begin(pool, FIXED_BG_OP_PROJ_PIPE, &pipe) == 0);
#endif
    busy = 1;
#ifndef FIXED_PREFILL_FAKE_PIPELINE
    CHECK(fixed_prefill_busy(p) == 1);
    for (int retry = 0; retry < 2; ++retry) {
        CHECK(fixed_prefill_destroy(p) == -1);
        CHECK(fixed_prefill_cleanup_pending(p) == 1);
        CHECK(!hmx_destroys);
        CHECK(fixed_prefill_live_allocations() == 3);
#ifdef FIXED_PREFILL_DESTROY_LIVE_POOL
        CHECK(p->projector == pool && fixed_projector_busy(pool));
#else
        CHECK(p->projector == (struct fixed_projector *)(uintptr_t)1);
#endif
        CHECK(p->hmx == (struct fixed_prefill_hmx *)(uintptr_t)2);
    }
#else
    CHECK(fixed_prefill_busy(p) == 0);
#endif
#ifdef FIXED_PREFILL_DESTROY_LIVE_POOL
    CHECK(fixed_pool_bg_join(pool) == 0);
    CHECK(!fixed_projector_busy(pool));
#endif
    busy = 0;
    CHECK(fixed_prefill_busy(p) == 0);
#ifndef FIXED_PREFILL_FAKE_PIPELINE
    // R11-P1-01: When HMX DMA is undrained, fixed_prefill_destroy MUST fail preflight BEFORE
    // destroying projector or freeing any allocation, keeping owner reachable!
    hmx_undrained = 1;
    CHECK(fixed_prefill_faulted(p) == 1);
    for (int retry = 0; retry < 2; ++retry) {
        CHECK(fixed_prefill_destroy(p) == -1);
        CHECK(!destroys && !hmx_destroys);
        CHECK(fixed_prefill_live_allocations() == 3);
        CHECK(p->hmx == (struct fixed_prefill_hmx *)(uintptr_t)2);
    }
    hmx_undrained = 0;
    // R13-P1-01: When HMX post-DMA cleanup (unlock/release/power-off) fails, projector is cleaned
    // once and p remains in CLEANUP_PENDING until HMX cleanup succeeds on retry.
    hmx_cleanup_fail = 1;
    CHECK(fixed_prefill_destroy(p) == -1);
    CHECK(fixed_prefill_cleanup_pending(p) == 1);
    CHECK(fixed_prefill_faulted(p) == 1);
    CHECK(!hmx_destroys && fixed_prefill_live_allocations() == 3);
    CHECK(p->projector == NULL && p->hmx == (struct fixed_prefill_hmx *)(uintptr_t)2);
    hmx_cleanup_fail = 0;
#endif
    CHECK(fixed_prefill_destroy(p) == 0);
    CHECK(fixed_prefill_live_allocations() == 0);
    CHECK(fixed_prefill_reverse_cleanup_ok());
#ifndef FIXED_PREFILL_FAKE_PIPELINE
#ifdef FIXED_PREFILL_DESTROY_LIVE_POOL
    CHECK(!destroys && hmx_destroys == 1);
#else
    CHECK(destroys == 1 && hmx_destroys == 1);
#endif
#else
    CHECK(!destroys && !hmx_destroys);
#endif
    puts("PREFILL_DESTROY_BUSY_UNIT PASS");
    return 0;
}
