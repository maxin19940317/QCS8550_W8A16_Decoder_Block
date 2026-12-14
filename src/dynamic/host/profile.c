// Segment attribution host: a few repeats of five (L, T) points in one DSP session.
#define _POSIX_C_SOURCE 200809L
#include "decoder_block.h"
#include "call_guard.h"
#include "qcs_decoder_block.h"
#include <remote.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef DECODER_BLOCK_PROFILE
#error "host_attr.c requires -DDECODER_BLOCK_PROFILE"
#endif

#ifdef DECODER_BLOCK_ATTN_AUDIT
#define REPEAT_COUNT 2  // the second repeat checks determinism
#else
#define REPEAT_COUNT 6  // rep 0 is warm-up
#endif
// Each arm has a wire value for bits 16 and up of `expected` and the worker count it must report.
#if defined(DECODER_BLOCK_MT_COMBO_GU) && defined(DECODER_BLOCK_MT_COMBO_DN)
#define ARM(gu, dn) {((gu) << 4) | (dn), (gu) > (dn) ? (gu) : (dn)}
static const struct { unsigned wire, workers; } arms[] = {
    ARM(1, 1), ARM(DECODER_BLOCK_MT_COMBO_GU, 1), ARM(1, DECODER_BLOCK_MT_COMBO_DN), ARM(DECODER_BLOCK_MT_COMBO_GU, DECODER_BLOCK_MT_COMBO_DN)};
#undef REPEAT_COUNT
#define REPEAT_COUNT 9  // warm-up plus eight, so each of four arms takes every position twice
#elif defined(DECODER_BLOCK_MT_AB)
#define ARM(gu, dn) {((gu) << 4) | (dn), (gu) > (dn) ? (gu) : (dn)}
static const struct { unsigned wire, workers; } arms[] = {
    ARM(1, 1), ARM(2, 1), ARM(4, 1), ARM(1, 2), ARM(1, 4)};
#elif defined(DECODER_BLOCK_FF_AB)
static const struct { unsigned wire, workers; } arms[] = {{1, DECODER_BLOCK_WORKERS}, {DECODER_BLOCK_WORKERS, DECODER_BLOCK_WORKERS}};
#undef REPEAT_COUNT
#define REPEAT_COUNT 7  // warm-up plus six, so each of two arms runs first three times
#elif defined(DECODER_BLOCK_T512_PROJ_AB)
static const struct { unsigned wire, workers; } arms[] = {
    {DECODER_BLOCK_T512_PROJ_32, DECODER_BLOCK_WORKERS},
    {DECODER_BLOCK_T512_PROJ_64, DECODER_BLOCK_WORKERS},
    {DECODER_BLOCK_T512_PROJ_REUSE, DECODER_BLOCK_WORKERS},
    {DECODER_BLOCK_T512_PROJ_NARROW, DECODER_BLOCK_WORKERS},
    {DECODER_BLOCK_T512_PROJ_PREP, DECODER_BLOCK_WORKERS},
    {DECODER_BLOCK_T512_PROJ_INPUT, DECODER_BLOCK_WORKERS},
};
#undef REPEAT_COUNT
#define REPEAT_COUNT 13  // warm-up plus twelve, so each arm takes every position twice
#elif defined(DECODER_BLOCK_T512_ATTN_AB)
static const struct { unsigned wire, workers; } arms[] = {
    {DECODER_BLOCK_T512_ATTN_ROW, DECODER_BLOCK_WORKERS},
    {DECODER_BLOCK_T512_ATTN_DISPATCH, DECODER_BLOCK_WORKERS},
    {DECODER_BLOCK_T512_ATTN_PAIR, DECODER_BLOCK_WORKERS},
    {DECODER_BLOCK_T512_ATTN_QUAD, DECODER_BLOCK_WORKERS},
    {DECODER_BLOCK_T512_ATTN_OCT, DECODER_BLOCK_WORKERS},
};
#undef REPEAT_COUNT
#define REPEAT_COUNT 11  // warm-up plus ten, so each arm takes every position twice
#elif defined(DECODER_BLOCK_T512_NORM_AB) || defined(DECODER_BLOCK_T512_QK16_AB)
static const struct { unsigned wire, workers; } arms[] = {
    {0, DECODER_BLOCK_WORKERS}, {1, DECODER_BLOCK_WORKERS},
};
#undef REPEAT_COUNT
#define REPEAT_COUNT 7
#elif defined(DECODER_BLOCK_T512_SWIGLU_AB)
static const struct { unsigned wire, workers; } arms[] = {
    {DECODER_BLOCK_SWIGLU_SCALAR, DECODER_BLOCK_WORKERS},
    {DECODER_BLOCK_SWIGLU_EXP, DECODER_BLOCK_WORKERS},
    {DECODER_BLOCK_SWIGLU_RECIP, DECODER_BLOCK_WORKERS},
};
#undef REPEAT_COUNT
#define REPEAT_COUNT 7  // warm-up plus six, so each arm runs first three times
#elif defined(DECODER_BLOCK_PF_AB)
static const struct { unsigned wire, workers; } arms[] = {{1, DECODER_BLOCK_WORKERS}, {8, DECODER_BLOCK_WORKERS}, {32, DECODER_BLOCK_WORKERS}};
#undef REPEAT_COUNT
#define REPEAT_COUNT 7  // warm-up plus six, so each of three arms takes every position twice
#elif defined(DECODER_BLOCK_ATTN_AB)
static const struct { unsigned wire, workers; } arms[] = {
    {DECODER_BLOCK_ATTN_SCALAR, DECODER_BLOCK_WORKERS}, {DECODER_BLOCK_ATTN_VECTOR, DECODER_BLOCK_WORKERS}, {DECODER_BLOCK_ATTN_VECTOR_PREFETCH, DECODER_BLOCK_WORKERS}};
#else
static const struct { unsigned wire, workers; } arms[] = {{0, DECODER_BLOCK_WORKERS}};
#endif
#if defined(DECODER_BLOCK_ATTN_AB) || defined(DECODER_BLOCK_MT_AB) || defined(DECODER_BLOCK_PF_AB) || defined(DECODER_BLOCK_FF_AB) || defined(DECODER_BLOCK_T512_PROFILE_AB)
#define HAS_ARMS 1
#endif
enum { ARMS = sizeof(arms) / sizeof(arms[0]), PREFIX_ARM = 0 };  // KV does not depend on the arm

static void *read_exact(const char *path, size_t size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    void *bytes = malloc(size);
    if (!bytes || fread(bytes, 1, size, f) != size || fgetc(f) != EOF || ferror(f)) {
        fprintf(stderr, "bad input %s\n", path);
        free(bytes);
        bytes = NULL;
    }
    fclose(f);
    return bytes;
}

static int64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return -1;
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

enum { REPEATS = REPEAT_COUNT };
static float stage[DECODER_BLOCK_BATCH * DECODER_BLOCK_HIDDEN];

static int invoke(remote_handle64 h, unsigned arm, unsigned l, unsigned t, const float *x, float *y,
                  struct decoder_block_response *reply, int64_t *ns) {
    int transport = -1;
    const int64_t start = now();
    const int ok = decoder_block_call(h, l | (arms[arm].wire << 16), l, t, arms[arm].workers, x, stage, y, reply, &transport);
    const int64_t stop = now();
    if (!ok || start < 0 || stop <= start)
        fprintf(stderr, "call failed L=%u T=%u transport=%d business=%u\n", l, t, transport, reply->status);
    *ns = stop - start;
    return ok && start >= 0 && stop > start ? 0 : -1;
}

static int truncate_to(remote_handle64 h, unsigned length) {
    int status = -1;
    const int rc = qcs_decoder_block_truncate(h, length, &status);
    if (rc || status) fprintf(stderr, "truncate failed L=%u transport=%d status=%d\n", length, rc, status);
    return rc || status ? -1 : 0;
}

#ifdef DECODER_BLOCK_T512_PROJ_AB
static int check_nonfinite(remote_handle64 h, unsigned arm, const float *input, float *y) {
    const unsigned rows = DECODER_BLOCK_BATCH;
    const size_t count = (size_t)rows * DECODER_BLOCK_HIDDEN;
    const size_t offsets[] = {0, count / 2, count - 1};
    const float invalid[] = {NAN, INFINITY, -INFINITY};
    float *bad = malloc(count * sizeof(float));
    if (!bad) return -1;
    memcpy(bad, input, count * sizeof(float));
    int failed = truncate_to(h, 0);
    for (unsigned i = 0; !failed && i < sizeof(offsets) / sizeof(offsets[0]); ++i) {
        struct decoder_block_response reply = {0};
        int transport = -1;
        bad[offsets[i]] = invalid[i];
        for (size_t j = 0; j < count; ++j) y[j] = 17.0f;
        const int accepted = decoder_block_call(h, arms[arm].wire << 16, 0, rows, arms[arm].workers,
                                                bad, stage, y, &reply, &transport);
        failed = accepted || transport || reply.status != DECODER_BLOCK_NONFINITE || reply.length;
        for (size_t j = 0; !failed && j < count; ++j) failed |= y[j] != 17.0f;
        bad[offsets[i]] = input[offsets[i]];
    }
    free(bad);
    if (failed) return -1;
    struct decoder_block_response reply;
    int64_t elapsed;
    if (invoke(h, arm, 0, rows, input, y, &reply, &elapsed)) return -1;
    if (memcmp(y, y + (size_t)(1 + arm) * count, count * sizeof(float))) return -1;
    fprintf(stderr, "T512 arm %u nonfinite rejection and retry PASS\n", arm);
    return 0;
}
#endif

static int collect(remote_handle64 h, const float *p1, const float *p2, const float *next, float *y, FILE *trace) {
#ifndef DECODER_BLOCK_T512_PROFILE_AB
    (void)next;
#endif
#ifdef DECODER_BLOCK_ATTN_AUDIT
    static const struct { const char *name; unsigned l, t, from_p2; } cases[] = {
        {"T4-L0", 0, 4, 0}, {"T512-L0", 0, 512, 0}, {"T1-L0", 0, 1, 0}, {"T1-L1", 1, 1, 0},
        {"T1-L2", 2, 1, 0}, {"T1-L3", 3, 1, 0}, {"T7-L254", 254, 7, 0}, {"T1-L255", 255, 1, 0},
        {"T1-L256", 256, 1, 0}, {"T1-L512", 512, 1, 1}, {"T1-L1024", 1024, 1, 1},
        {"T1-L2048", 2048, 1, 1}, {"T1-L3968", 3968, 1, 1}, {"T128-L3968", 3968, 128, 1},
        {"T1-L4095", 4095, 1, 1},
    };
#elif defined(DECODER_BLOCK_T512_PROFILE_AB)
    static const struct { const char *name; unsigned l, t, from_p2; } cases[] = {{"T512", 0, 512, 0}};
#elif defined(DECODER_BLOCK_PF_AB)
    static const struct { const char *name; unsigned l, t, from_p2; } cases[] = {
        {"T1-L0", 0, 1, 0}, {"T128", 0, 128, 0}, {"T512", 0, 512, 0}, {"T1-L256", 256, 1, 0},
        {"T7-L254", 254, 7, 0}, {"T1-L3968", 3968, 1, 1}, {"T128-L3968", 3968, 128, 1},
    };
#else
    static const struct { const char *name; unsigned l, t, from_p2; } cases[] = {
        {"T1-L0", 0, 1, 0}, {"T128", 0, 128, 0}, {"T512", 0, 512, 0},
        {"T1-L256", 256, 1, 0}, {"T1-L3968", 3968, 1, 1},
    };
#endif
    struct decoder_block_response reply;
    int64_t ns;
    unsigned length = 0, from = 0;
    for (unsigned c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
        const float *hidden = cases[c].from_p2 ? p2 : p1;
        // A prefix is only reusable when it was built from the same hidden file.
        const unsigned keep = cases[c].from_p2 == from && length <= cases[c].l ? length : 0;
        if (truncate_to(h, keep)) return -1;
        from = cases[c].from_p2;
        for (length = keep; length < cases[c].l; ) {
            const unsigned left = cases[c].l - length, t = left < DECODER_BLOCK_BATCH ? left : DECODER_BLOCK_BATCH;
            if (invoke(h, PREFIX_ARM, length, t, hidden + (size_t)length * DECODER_BLOCK_HIDDEN, y, &reply, &ns)) return -1;
            length += t;
        }
        const size_t n = (size_t)cases[c].t * DECODER_BLOCK_HIDDEN;
        for (unsigned rep = 0; rep < REPEATS; ++rep) {
            for (unsigned i = 0; i < ARMS; ++i) {
                const unsigned arm = (rep + i) % ARMS;  // arms alternate and rotate their order
                if (truncate_to(h, cases[c].l)) return -1;
                if (invoke(h, arm, cases[c].l, cases[c].t, hidden + (size_t)cases[c].l * DECODER_BLOCK_HIDDEN,
                           y, &reply, &ns)) return -1;
                fprintf(trace, "%s\t%u\t%u\t%u\t%" PRId64, cases[c].name, rep, cases[c].l, cases[c].t, ns);
                for (int s = 0; s < DECODER_BLOCK_SEGMENTS; ++s) fprintf(trace, "\t%" PRIu64, reply.ticks[s]);
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
                for (int p = 0; p < DECODER_AV16_DETAIL_WORKERS; ++p)
                    for (int f = 0; f < DECODER_AV16_DETAIL_FIELDS; ++f)
                        fprintf(trace, "\t%" PRIu64, reply.av16_detail[p][f]);
#endif
#ifdef DECODER_BLOCK_PROFILE
                for (int k = 0; k < DECODER_BLOCK_EXP_KINDS; ++k)
                    fprintf(trace, "\t%" PRIu64 "\t%" PRIu64, reply.exp_calls[k], reply.exp_skippable[k]);
#endif
#ifdef DECODER_BLOCK_T512_PROFILE_AB
                fprintf(trace, "\t%" PRIu64 "\t%" PRIu64, reply.attn_jobs, reply.attn_wait_ticks);
#endif
#ifdef DECODER_BLOCK_T512_PROJ_AB
                fprintf(trace, "\t%" PRIu64 "\t%" PRIu64, reply.proj_packs, reply.proj_narrow);
#endif
#ifdef HAS_ARMS
                fprintf(trace, "\t%u", arm);
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
                fprintf(trace, "\t%u\t%u", reply.ffn[DECODER_BLOCK_FF_CHECKED], reply.ffn[DECODER_BLOCK_FF_MISMATCH]);
#endif
#ifdef DECODER_BLOCK_ATTN_AUDIT
                for (int a = 0; a < DECODER_BLOCK_AUDITS; ++a) fprintf(trace, "\t%.9g", reply.audit[a]);
#endif
                fputc('\n', trace);
                if (fflush(trace)) return -1;
                // The first output of each arm is saved; later repeats must reproduce it.
                float *first = y + (size_t)(1 + arm) * DECODER_BLOCK_BATCH * DECODER_BLOCK_HIDDEN;
                if (!rep) {
                    memcpy(first, y, n * 4);
                    char path[64];
                    if (ARMS > 1) snprintf(path, sizeof(path), "%s.arm%u.y.f32", cases[c].name, arm);
                    else snprintf(path, sizeof(path), "%s.y.f32", cases[c].name);
                    FILE *f = fopen(path, "wbx");
                    if (!f) { perror(path); return -1; }
                    const int failed = fwrite(y, 4, n, f) != n;
                    if (fclose(f) || failed) return -1;
                } else if (memcmp(first, y, n * 4)) {
                    fprintf(stderr, "output changed between repeats: %s arm=%u\n", cases[c].name, arm);
                    return -1;
                }
            }
        }
#ifdef HAS_ARMS
        // K/V must not depend on the arm; compare the rows each arm commits.
        for (unsigned arm = 0; arm < ARMS; ++arm) {
            const unsigned total = cases[c].l + cases[c].t;
            const size_t bytes = (size_t)total * DECODER_BLOCK_KV * 4;
#ifdef DECODER_BLOCK_T512_PROFILE_AB
            const size_t storage = bytes + DECODER_BLOCK_KV * 4;
#else
            const size_t storage = bytes;
#endif
            if (truncate_to(h, cases[c].l) ||
                invoke(h, arm, cases[c].l, cases[c].t, hidden + (size_t)cases[c].l * DECODER_BLOCK_HIDDEN,
                       y, &reply, &ns)) return -1;
            unsigned char *k = malloc(storage), *v = malloc(storage);
            int failed = !k || !v || qcs_decoder_block_read_kv(h, total, k, bytes, v, bytes);
            char path[64];
            snprintf(path, sizeof(path), "%s.arm%u.kv.bin", cases[c].name, arm);
            FILE *f = failed ? NULL : fopen(path, "wbx");
            const size_t skip = (size_t)cases[c].l * DECODER_BLOCK_KV * 4;
            failed = !f || fwrite(k + skip, 1, bytes - skip, f) != bytes - skip ||
                     fwrite(v + skip, 1, bytes - skip, f) != bytes - skip;
            if (f && fclose(f)) failed = 1;
#ifdef DECODER_BLOCK_T512_PROFILE_AB
            if (!failed) {
                failed = invoke(h, arm, total, 1, next, y, &reply, &ns);
                if (!failed) {
                    snprintf(path, sizeof(path), "%s.arm%u.next_y.f32", cases[c].name, arm);
                    f = fopen(path, "wbx");
                    failed = !f || fwrite(y, sizeof(float), DECODER_BLOCK_HIDDEN, f) != DECODER_BLOCK_HIDDEN;
                    if (f && fclose(f)) failed = 1;
                }
                if (!failed) {
                    failed = qcs_decoder_block_read_kv(h, total + 1, k, storage, v, storage);
                    snprintf(path, sizeof(path), "%s.arm%u.next_kv.bin", cases[c].name, arm);
                    f = failed ? NULL : fopen(path, "wbx");
                    failed = !f || fwrite(k, 1, storage, f) != storage || fwrite(v, 1, storage, f) != storage;
                    if (f && fclose(f)) failed = 1;
                }
            }
#endif
            free(k); free(v);
            if (failed) return -1;
#ifdef DECODER_BLOCK_T512_PROJ_AB
            if (arm >= DECODER_BLOCK_T512_PROJ_PREP && check_nonfinite(h, arm, p1, y)) return -1;
#endif
        }
#endif
        // Leave the session at the prefix so a longer prefix can extend it.
        if (truncate_to(h, cases[c].l)) return -1;
        length = cases[c].l;
    }
    return 0;
}

int main(void) {
    int ok = 0, opened = 0;
    remote_handle64 handle = 0;
    void *w = read_exact("../weights.bin", DECODER_BLOCK_WEIGHT_BYTES);
    void *c = read_exact("../constants.bin", DECODER_BLOCK_CONSTANT_BYTES);
    float *p1 = read_exact("../hidden_short.f32", (size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_HIDDEN * 4);
    float *p2 = read_exact("../hidden_long.f32", (size_t)DECODER_BLOCK_CAPACITY * DECODER_BLOCK_HIDDEN * 4);
    float *next = NULL;
#ifdef DECODER_BLOCK_T512_PROFILE_AB
    next = read_exact("../hidden_next.f32", DECODER_BLOCK_HIDDEN * sizeof(float));
#endif
    float *y = malloc((size_t)(1 + ARMS) * DECODER_BLOCK_BATCH * DECODER_BLOCK_HIDDEN * 4);
    FILE *trace = fopen("attr.tsv", "wx");
    if (!w || !c || !p1 || !p2 || !y || !trace) goto done;
#ifdef DECODER_BLOCK_T512_PROFILE_AB
    if (!next) goto done;
#endif
    fprintf(trace, "case\trep\tL\tT\thost_ns\tqkv_prep\tqkv_linear\tbias_rope\tqk\tsoftmax\tav\t"
                   "o\tffn_prep\tgate_up\tswiglu\tdown_quant\tdown\tcommit"
                   "\tproj_pack\tproj_move\tproj_hmx\tproj_readback\tproj_tail"
                   "\tproj_clear\to_quant\tdown_residual"
#ifdef DECODER_BLOCK_T512_PROJ_AB
                   "\tinput_check"
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
                   "\tswiglu_exp_workers\tswiglu_finish_workers\tswiglu_quant_workers"
#endif
#ifdef DECODER_BLOCK_T512_NORM_AB
                   "\tattn_norm_workers"
#endif
#ifdef DECODER_BLOCK_T512_QK16_AB
                   "\tqk16_key\tqk16_query\tqk16_hmx\tqk16_restore"
#endif
#ifdef DECODER_BLOCK_T512_AV16_TIMING
                   "\tav16_v_quant\tav16_v_pack\tav16_qk\tav16_worker_wall"
                   "\tav16_softmax_workers\tav16_p16_workers\tav16_p_pack"
                   "\tav16_hmx\tav16_restore\tav16_tail_workers\tav16_divide_workers\tav16_final_wall"
#endif
#ifdef DECODER_BLOCK_T512_AV16_SOFTMAX_DETAIL
                   "\tav16_w0_max\tav16_w0_short\tav16_w0_prep\tav16_w0_qh\tav16_w0_fallback\tav16_w0_pack\tav16_w0_tail\tav16_w0_total\tav16_w0_rows\tav16_w0_short_rows\tav16_w0_long_rows\tav16_w0_elements\tav16_w0_tail_elements\tav16_w0_fallback_rows\tav16_w0_reserved0\tav16_w0_reserved1"
                   "\tav16_w1_max\tav16_w1_short\tav16_w1_prep\tav16_w1_qh\tav16_w1_fallback\tav16_w1_pack\tav16_w1_tail\tav16_w1_total\tav16_w1_rows\tav16_w1_short_rows\tav16_w1_long_rows\tav16_w1_elements\tav16_w1_tail_elements\tav16_w1_fallback_rows\tav16_w1_reserved0\tav16_w1_reserved1"
                   "\tav16_w2_max\tav16_w2_short\tav16_w2_prep\tav16_w2_qh\tav16_w2_fallback\tav16_w2_pack\tav16_w2_tail\tav16_w2_total\tav16_w2_rows\tav16_w2_short_rows\tav16_w2_long_rows\tav16_w2_elements\tav16_w2_tail_elements\tav16_w2_fallback_rows\tav16_w2_reserved0\tav16_w2_reserved1"
                   "\tav16_w3_max\tav16_w3_short\tav16_w3_prep\tav16_w3_qh\tav16_w3_fallback\tav16_w3_pack\tav16_w3_tail\tav16_w3_total\tav16_w3_rows\tav16_w3_short_rows\tav16_w3_long_rows\tav16_w3_elements\tav16_w3_tail_elements\tav16_w3_fallback_rows\tav16_w3_reserved0\tav16_w3_reserved1"
#endif
                   "\texp_softmax_calls\texp_softmax_skip\texp_swiglu_calls\texp_swiglu_skip"
#ifdef DECODER_BLOCK_T512_PROFILE_AB
                   "\tattn_jobs\tattn_wait_ticks"
#endif
#ifdef DECODER_BLOCK_T512_PROJ_AB
                   "\tproj_packs\tproj_narrow"
#endif
#ifdef HAS_ARMS
                   "\tarm"
#endif
#ifdef DECODER_BLOCK_FF_AUDIT
                   "\tff_checked\tff_mismatch"
#endif
#ifdef DECODER_BLOCK_ATTN_AUDIT
                   "\tqk_abs\tqk_rel\tprob_abs\tav_rel\tatt_rel"
#endif
                   "\n");
    struct remote_rpc_control_unsigned_module ctl = {CDSP_DOMAIN_ID, 1};
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &ctl, sizeof(ctl));
    fprintf(stderr, "unsigned rc=%d\n", rc);
    if (rc) goto done;
    rc = qcs_decoder_block_open(qcs_decoder_block_URI CDSP_DOMAIN, &handle);
    fprintf(stderr, "open rc=%d\n", rc);
    if (rc) goto done;
    opened = 1;
    int business = -1;
    rc = qcs_decoder_block_load(handle, w, DECODER_BLOCK_WEIGHT_BYTES, c, DECODER_BLOCK_CONSTANT_BYTES, &business);
    fprintf(stderr, "load rc=%d status=%d\n", rc, business);
    if (rc || business) goto done;
    ok = !collect(handle, p1, p2, next, y, trace);
done:
    if (opened && qcs_decoder_block_close(handle)) {
        fprintf(stderr, "close failed\n");
        ok = 0;
    }
    if (trace && fclose(trace)) ok = 0;
    free(y); free(next); free(p2); free(p1); free(c); free(w);
    return ok ? 0 : 1;
}
