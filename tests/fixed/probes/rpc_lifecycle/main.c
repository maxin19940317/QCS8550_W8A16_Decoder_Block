#define _POSIX_C_SOURCE 200809L
#include "decoder_block.h"
#include "qcs_decoder_block.h"
#include "rpc_errors.h"
#include <AEEStdErr.h>
#include <remote.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

enum { ATTEMPTS = 4, SENTINEL = 0xa5 };
#define INPUT_BYTES ((size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_HIDDEN * sizeof(float))
#define OUTPUT_BYTES ((size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_HIDDEN * sizeof(uint16_t))
#define KV_BYTES ((size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_KV * sizeof(uint16_t))
#define KV_ROW_BYTES ((size_t)DECODER_BLOCK_KV * sizeof(uint16_t))
_Static_assert(INPUT_BYTES <= INT_MAX && OUTPUT_BYTES <= INT_MAX && KV_BYTES <= INT_MAX,
               "RPC lengths must fit int");
_Static_assert(sizeof(struct decoder_block_response) <= INT_MAX, "response too large");

struct call {
    remote_handle64 handle;
    const unsigned char *hidden;
    unsigned char *y;
    struct decoder_block_response reply;
    unsigned char *wire_y;
    struct decoder_block_response wire_reply;
    int wire_changed, committed;
    atomic_int entered;
    int rc;
    int64_t start, end;
};

static int64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return -1;
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static int filled(const void *ptr, size_t n) {
    const unsigned char *p = ptr;
    for (size_t i = 0; i < n; ++i) if (p[i] != SENTINEL) return 0;
    return 1;
}

static int reply_valid(const struct decoder_block_response *r) {
    return r->magic == DECODER_BLOCK_MAGIC && r->version == DECODER_BLOCK_VERSION &&
           r->status == DECODER_BLOCK_OK && r->backend == DECODER_BLOCK_FIXED &&
           r->workers == DECODER_BLOCK_FIXED_WORKERS && r->length == DECODER_BLOCK_BATCH;
}

static void *run(void *arg) {
    struct call *c = arg;
    memset(c->y, SENTINEL, OUTPUT_BYTES);
    memset(&c->reply, SENTINEL, sizeof(c->reply));
    unsigned char *wire_y = c->wire_y ? c->wire_y : c->y;
    struct decoder_block_response *wire_reply = c->wire_y ? &c->wire_reply : &c->reply;
    memset(wire_y, SENTINEL, OUTPUT_BYTES);
    memset(wire_reply, SENTINEL, sizeof(*wire_reply));
    c->committed = 0;
    c->start = now_ns();
    atomic_store_explicit(&c->entered, 1, memory_order_release);
    c->rc = qcs_decoder_block_run(c->handle, 0, DECODER_BLOCK_BATCH, c->hidden, (int)INPUT_BYTES,
                                 wire_y, (int)OUTPUT_BYTES, (unsigned char *)wire_reply, sizeof(*wire_reply));
    c->end = now_ns();
    c->wire_changed = !filled(wire_y, OUTPUT_BYTES) || !filled(wire_reply, sizeof(*wire_reply));
    if (!c->rc && reply_valid(wire_reply)) {
        if (c->wire_y) {
            memcpy(c->y, wire_y, OUTPUT_BYTES);
            memcpy(&c->reply, wire_reply, sizeof(c->reply));
        }
        c->committed = 1;
    }
    return NULL;
}

static int valid(const struct call *c) {
    return !c->rc && c->start >= 0 && c->end >= c->start &&
           reply_valid(&c->reply);
}

struct contender {
    struct call *primary, *other;
    const unsigned char *baseline;
    unsigned char *k, *v, *wire_k, *wire_v;
    unsigned op;
    int status, rc, wire_changed, committed;
    int64_t start, end;
};

static void *compete(void *arg) {
    struct contender *c = arg;
    while (!atomic_load_explicit(&c->primary->entered, memory_order_acquire)) {
        struct timespec pause = {0, 100000}; nanosleep(&pause, NULL);
    }
    struct timespec pause = {0, 2000000}; nanosleep(&pause, NULL);
    c->start = now_ns();
    remote_handle64 h = c->primary->handle;
    switch (c->op) {
    case 0: c->rc = qcs_decoder_block_truncate(h, 0, &c->status); break;
    case 1:
        memset(c->wire_k, SENTINEL, KV_BYTES); memset(c->wire_v, SENTINEL, KV_BYTES);
        c->rc = qcs_decoder_block_read_kv(h, DECODER_BLOCK_BATCH, c->wire_k, (int)KV_BYTES,
                                       c->wire_v, (int)KV_BYTES);
        c->wire_changed = !filled(c->wire_k, KV_BYTES) || !filled(c->wire_v, KV_BYTES);
        if (!c->rc) {
            memcpy(c->k, c->wire_k, KV_BYTES); memcpy(c->v, c->wire_v, KV_BYTES);
            c->committed = 1;
        }
        break;
    case 2: c->rc = qcs_decoder_block_write_kv(h, 1, c->baseline + OUTPUT_BYTES, (int)KV_ROW_BYTES,
                                             c->baseline + OUTPUT_BYTES + KV_BYTES, (int)KV_ROW_BYTES, &c->status); break;
    default:
        run(c->other); c->rc = c->other->rc;
        c->wire_changed = c->other->wire_changed; c->committed = c->other->committed;
        break;
    }
    if (c->op == 0 || c->op == 2) c->wire_changed = !filled(&c->status, sizeof(c->status));
    c->end = now_ns();
    return NULL;
}

static void join_or_exit(pthread_t thread, FILE *log) {
    int rc = pthread_join(thread, NULL);
    if (rc) {
        fprintf(stderr, "pthread_join rc=%d; exiting without freeing live client state\n", rc);
        fflush(log); fflush(stderr); _Exit(1);
    }
}

static int reset(remote_handle64 h) {
    int status = -1;
    int rc = qcs_decoder_block_truncate(h, 0, &status);
    return rc || status;
}

static unsigned char *read_input(const char *dir, const char *name, size_t expected, int *length) {
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (n < 0 || (size_t)n >= sizeof(path)) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    unsigned char *p = NULL;
    long size = -1;
    if (!fseek(f, 0, SEEK_END)) size = ftell(f);
    if (size > 0 && size <= INT_MAX && (expected ? (size_t)size == expected : size <= (1 << 20)) &&
        !fseek(f, 0, SEEK_SET)) p = malloc((size_t)size);
    if (p && fread(p, 1, (size_t)size, f) != (size_t)size) { free(p); p = NULL; }
    if (fclose(f)) { free(p); p = NULL; }
    if (p) *length = (int)size;
    return p;
}

static int save(const char *out, const char *tag, const char *tensor, const void *data, size_t n) {
    char path[4096];
    int size = snprintf(path, sizeof(path), "%s/%s.%s.u16", out, tag, tensor);
    if (size < 0 || (size_t)size >= sizeof(path)) return -1;
    FILE *f = fopen(path, "wbx");
    if (!f) return -1;
    int bad = fwrite(data, 1, n, f) != n;
    return fclose(f) || bad ? -1 : 0;
}

static int capture(struct call *c, unsigned char *k, unsigned char *v, const char *out, const char *tag,
                   const unsigned char *baseline) {
    if (!valid(c)) return -1;
    if (qcs_decoder_block_read_kv(c->handle, DECODER_BLOCK_BATCH, k, (int)KV_BYTES, v, (int)KV_BYTES))
        return -1;
    /* Archive even a mismatching committed result for independent CPU comparison. */
    if (save(out, tag, "hidden_out", c->y, OUTPUT_BYTES) || save(out, tag, "k", k, KV_BYTES) ||
        save(out, tag, "v", v, KV_BYTES)) return -1;
    return baseline && (memcmp(c->y, baseline, OUTPUT_BYTES) ||
                        memcmp(k, baseline + OUTPUT_BYTES, KV_BYTES) ||
                        memcmp(v, baseline + OUTPUT_BYTES + KV_BYTES, KV_BYTES)) ? -1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: rpc_lifecycle_probe INPUT_DIR NEW_OUTPUT_DIR\n");
        return 1;
    }
    if (mkdir(argv[2], 0700)) { perror("new output directory"); return 1; }
    char path[4096];
    int pn = snprintf(path, sizeof(path), "%s/events.tsv", argv[2]);
    if (pn < 0 || (size_t)pn >= sizeof(path)) return 1;
    FILE *log = fopen(path, "wx");
    if (!log) return 1;
    fprintf(log, "op\tattempt\tprimary_start_ns\tprimary_end_ns\tcontender_start_ns\tcontender_end_ns\tprimary_rc\tcontender_rc\toutputs_unchanged\tresult\tprimary_hex\tcontender_hex\tprimary_error\tcontender_error\twire_changed\tpublic_committed\n");
    int result = 1, opened = 0, wn = 0, pnbytes = 0, hn = 0;
    remote_handle64 h = 0;
    unsigned char *weights = read_input(argv[1], "fixed_weights.bin", DECODER_BLOCK_WEIGHT_BYTES, &wn);
    unsigned char *profile = read_input(argv[1], "fixed_t512.bin", 0, &pnbytes);
    unsigned char *hidden = read_input(argv[1], "hidden_short.f32", INPUT_BYTES, &hn);
    unsigned char *baseline = malloc(OUTPUT_BYTES + 2 * KV_BYTES);
    unsigned char *k = malloc(KV_BYTES), *v = malloc(KV_BYTES);
    unsigned char *wire_k = malloc(KV_BYTES), *wire_v = malloc(KV_BYTES);
    struct call *primary = calloc(1, sizeof(*primary)), *other = calloc(1, sizeof(*other));
    if (primary) primary->y = malloc(OUTPUT_BYTES);
    if (other) other->y = malloc(OUTPUT_BYTES);
    if (other) other->wire_y = malloc(OUTPUT_BYTES);
    if (!weights || !profile || !hidden || !baseline || !k || !v || !wire_k || !wire_v || !primary || !other ||
        !primary->y || !other->y || !other->wire_y) goto done;
    atomic_init(&primary->entered, 0);
    atomic_init(&other->entered, 0);
    struct remote_rpc_control_unsigned_module ctl = {CDSP_DOMAIN_ID, 1};
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &ctl, sizeof(ctl));
    fprintf(stderr, "unsigned rc=%d\n", rc);
    if (rc) goto done;
    rc = qcs_decoder_block_open(qcs_decoder_block_URI CDSP_DOMAIN, &h);
    fprintf(stderr, "open rc=%d\n", rc);
    if (rc) goto done;
    opened = 1;
    int status = -1;
    rc = qcs_decoder_block_load(h, weights, wn, profile, pnbytes, &status);
    fprintf(stderr, "load rc=%d status=%d response_bytes=%zu busy_rc=%d\n",
            rc, status, sizeof(primary->reply), (int)AEE_EITEMBUSY);
    if (rc || status) goto done;
    primary->handle = other->handle = h;
    primary->hidden = other->hidden = hidden;
    if (reset(h)) goto done;
    run(primary);
    if (capture(primary, k, v, argv[2], "baseline", NULL)) goto done;
    memcpy(baseline, primary->y, OUTPUT_BYTES);
    memcpy(baseline + OUTPUT_BYTES, k, KV_BYTES);
    memcpy(baseline + OUTPUT_BYTES + KV_BYTES, v, KV_BYTES);

    const char *names[] = {"truncate", "read_kv", "write_kv", "run"};
    int missing = 0;
    for (unsigned op = 0; op < 4; ++op) {
        int covered = 0;
        for (unsigned attempt = 0; attempt < ATTEMPTS && !covered; ++attempt) {
            if (reset(h)) goto done;
            memset(k, SENTINEL, KV_BYTES); memset(v, SENTINEL, KV_BYTES);
            struct contender c = {.primary = primary, .other = other, .baseline = baseline,
                                  .k = k, .v = v, .wire_k = wire_k, .wire_v = wire_v, .op = op};
            memset(&c.status, SENTINEL, sizeof(c.status));
            atomic_store(&primary->entered, 0);
            pthread_t thread;
            if (pthread_create(&thread, NULL, compete, &c)) goto done;
            /* Keep load, HMX execution and serial close on the owner host thread. */
            run(primary);
            join_or_exit(thread, log);
            rc = c.rc;
            int64_t start = c.start, stop = c.end;
            int unchanged = op == 1 ? filled(k, KV_BYTES) && filled(v, KV_BYTES) :
                            op == 3 ? filled(other->y, OUTPUT_BYTES) && filled(&other->reply, sizeof(other->reply)) :
                                      filled(&c.status, sizeof(c.status));
            covered = rpc_error_is(rc, AEE_EITEMBUSY);
            int refused_idle = rpc_error_is(rc, AEE_EBADSTATE) && unchanged;
            int allowed_contender = covered || !rc || refused_idle ||
                                    (op == 1 && rpc_error_is(rc, AEE_EBADPARM));
            int bad = !valid(primary) || !allowed_contender || (covered && !unchanged) ||
                      (op == 3 && !rc && !c.committed) || start < 0 || stop < start;
            fprintf(log, "%s\t%u\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%d\t%d\t%d\t%s\t0x%08" PRIx32 "\t0x%08" PRIx32 "\t%s\t%s\t%d\t%d\n",
                    names[op], attempt, primary->start, primary->end, start, stop, primary->rc, rc,
                    unchanged, bad ? "FAIL" : covered ? "BUSY_OBSERVED" : "UNVERIFIED_NO_BUSY",
                    (uint32_t)primary->rc, (uint32_t)rc, rpc_error_name(primary->rc), rpc_error_name(rc),
                    c.wire_changed, c.committed);
            if (fflush(log)) goto done;
            if (bad) {
                fprintf(stderr, "%s failed primary=%d/0x%08" PRIx32 "(%s) contender=%d/0x%08" PRIx32 "(%s) unchanged=%d\n",
                        names[op], primary->rc, (uint32_t)primary->rc, rpc_error_name(primary->rc),
                        rc, (uint32_t)rc, rpc_error_name(rc), unchanged);
                goto done;
            }
            if (!covered) continue; /* A serialized or early contender does not prove a service failure. */
            if (!unchanged || !valid(primary) || start < 0 || stop < start) goto done;
            char tag[64];
            snprintf(tag, sizeof(tag), "%s.concurrent", names[op]);
            if (capture(primary, k, v, argv[2], tag, baseline)) goto done;
            /* Retry the same operation only after the primary has completed and KV is verified. */
            status = -1;
            if (op == 0 && reset(h)) goto done;
            if (op == 1 && (qcs_decoder_block_read_kv(h, DECODER_BLOCK_BATCH, k, (int)KV_BYTES, v, (int)KV_BYTES) ||
                           memcmp(k, baseline + OUTPUT_BYTES, KV_BYTES) ||
                           memcmp(v, baseline + OUTPUT_BYTES + KV_BYTES, KV_BYTES))) goto done;
            if (op == 2) {
                if (qcs_decoder_block_write_kv(h, 1, baseline + OUTPUT_BYTES, (int)KV_ROW_BYTES,
                                               baseline + OUTPUT_BYTES + KV_BYTES, (int)KV_ROW_BYTES, &status) || status ||
                    qcs_decoder_block_read_kv(h, 1, k, (int)KV_ROW_BYTES, v, (int)KV_ROW_BYTES) ||
                    memcmp(k, baseline + OUTPUT_BYTES, KV_ROW_BYTES) ||
                    memcmp(v, baseline + OUTPUT_BYTES + KV_BYTES, KV_ROW_BYTES)) goto done;
            }
            if (reset(h)) goto done;
            run(primary);
            snprintf(tag, sizeof(tag), "%s.retry", names[op]);
            if (capture(primary, k, v, argv[2], tag, baseline)) goto done;
            fprintf(stderr, "%s BUSY/output invariance/completion/serial retry: PASS\n", names[op]);
        }
        if (!covered) ++missing;
    }
    /* Idle cross-thread execution must be refused before it can touch HMX or commit output/KV. */
    if (reset(h)) goto done;
    pthread_t idle;
    if (pthread_create(&idle, NULL, run, other)) goto done;
    join_or_exit(idle, log);
    int idle_unchanged = filled(other->y, OUTPUT_BYTES) && filled(&other->reply, sizeof(other->reply));
    int refused = rpc_error_is(other->rc, AEE_EBADSTATE) && idle_unchanged;
    fprintf(log, "idle_cross_thread_run\t0\t0\t0\t%" PRId64 "\t%" PRId64 "\t0\t%d\t%d\t%s\t0x00000000\t0x%08" PRIx32 "\tSUCCESS\t%s\t%d\t%d\n",
            other->start, other->end, other->rc, idle_unchanged, refused ? "BADSTATE_REFUSED" : "FAIL",
            (uint32_t)other->rc, rpc_error_name(other->rc), other->wire_changed, other->committed);
    if (fflush(log) || !refused) goto done;
    /* No reset here: the successful expected=0 call also checks that refusal did not advance KV. */
    run(primary);
    if (capture(primary, k, v, argv[2], "idle_owner.retry", baseline)) goto done;
    result = missing ? 2 : 0;
done:
    /* Every thread was joined. A failed ordinary release must never trigger raw handle close. */
    if (opened) {
        int release_status = -1;
        int release_rc = qcs_decoder_block_release(h, &release_status);
        fprintf(stderr, "serial_release rc=%d hex=0x%08" PRIx32 " error=%s status=%d status_valid=%d\n",
                release_rc, (uint32_t)release_rc, rpc_error_name(release_rc), release_status, !release_rc);
        fprintf(log, "# serial_release_rc=%d serial_release_status=%d status_valid=%d\n",
                release_rc, release_status, !release_rc);
        if (release_rc || release_status) {
            fprintf(stderr, "serial_close SKIPPED: release failed; no raw close or automatic retry\n");
            fprintf(log, "# serial_close=SKIPPED_RELEASE_FAILED\n");
            result = 1;
        } else {
            int close_rc = qcs_decoder_block_close(h);
            fprintf(stderr, "serial_close rc=%d hex=0x%08" PRIx32 " error=%s\n",
                    close_rc, (uint32_t)close_rc, rpc_error_name(close_rc));
            fprintf(log, "# serial_close_rc=%d\n", close_rc);
            if (close_rc) result = 1;
        }
    }
    fprintf(log, "# result=%s exit=%d raw_concurrent_close=NOT_RUN\n",
            result == 0 ? "PASS" : result == 2 ? "UNVERIFIED" : "FAIL", result);
    if (fclose(log)) result = 1;
    if (other) { free(other->wire_y); free(other->y); }
    free(other);
    if (primary) free(primary->y);
    free(primary); free(wire_v); free(wire_k); free(v); free(k); free(baseline); free(hidden); free(profile); free(weights);
    fprintf(stderr, "RPC_LIFECYCLE_RESULT=%s\n", result == 0 ? "PASS" : result == 2 ? "UNVERIFIED" : "FAIL");
    return result;
}
