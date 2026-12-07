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

struct run {
    remote_handle64 handle;
    const float *hidden, *next;
    float *input, *stage, *output, *key, *value, *initial_key, *initial_value;
    FILE *trace;
    unsigned begin, end, batch;
};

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

static int finite(const float *x, size_t n) {
    for (size_t i = 0; i < n; ++i) if (!isfinite(x[i])) return 0;
    return 1;
}

static int emit(unsigned rep, const char *tensor, const float *data, size_t rows, size_t width) {
    char path[64];
    snprintf(path, sizeof(path), "rep%u.%s.f32", rep, tensor);
    FILE *f = fopen(path, "wbx");
    if (!f) { perror(path); return -1; }
    int failed = fwrite(data, sizeof(float), rows * width, f) != rows * width;
    return fclose(f) || failed ? -1 : 0;
}

static int invoke(struct run *r, unsigned rep, unsigned l, unsigned t, const float *x,
                  float *y, const char *phase) {
    struct decoder_block_response reply = {0};
    const size_t n = t * DECODER_BLOCK_HIDDEN;
    int transport = -1;
    const int64_t start = now();
    memcpy(r->input, x, n * sizeof(float));
    const int valid = decoder_block_call(r->handle, l, l, t, DECODER_BLOCK_WORKERS, r->input, r->stage, y, &reply, &transport);
    const int64_t stop = now();
    fprintf(r->trace, "%s\t%u\t%u\t%u\t%" PRId64 "\t%" PRId64 "\t%d\t%u\t%u\t%u\t%u\t%u\t%d\n",
            phase, rep, l, t, start, stop, transport, reply.status, reply.magic, reply.backend,
            reply.workers, reply.length, valid && start >= 0 && stop > start);
    if (fflush(r->trace) || !valid || start < 0 || stop <= start) {
        fprintf(stderr, "call failed phase=%s rep=%u L=%u T=%u transport=%d business=%u\n",
                phase, rep, l, t, transport, reply.status);
        return -1;
    }
    return 0;
}

static int read_kv(struct run *r, unsigned rows, float *key, float *value) {
    const size_t count = rows * DECODER_BLOCK_KV;
    memset(key, 0xff, count * 4);
    memset(value, 0xff, count * 4);
    const int rc = qcs_decoder_block_read_kv(r->handle, rows, (unsigned char *)key, count * 4,
                                   (unsigned char *)value, count * 4);
    if (rc || !finite(key, count) || !finite(value, count)) {
        fprintf(stderr, "KV readback failed at L=%u transport=%d\n", rows, rc);
        return -1;
    }
    return 0;
}

static int collect(struct run *r, unsigned repeats) {
    if (r->begin != 0) {
        for (unsigned l = 0; l < r->begin; ++l)
            if (invoke(r, 0, l, 1, r->hidden + l * DECODER_BLOCK_HIDDEN, r->output, "initial")) return -1;
        if (read_kv(r, r->begin, r->initial_key, r->initial_value) ||
            emit(0, "initial_k", r->initial_key, r->begin, DECODER_BLOCK_KV) ||
            emit(0, "initial_v", r->initial_value, r->begin, DECODER_BLOCK_KV)) return -1;
    }
    for (unsigned rep = 0; rep < repeats; ++rep) {
        int business = -1;
        const int64_t start = now();
        int rc = qcs_decoder_block_truncate(r->handle, r->begin, &business);
        const int64_t stop = now();
        fprintf(stderr, "reset rep=%u start=%" PRId64 " end=%" PRId64 " transport=%d status=%d\n",
                rep, start, stop, rc, business);
        if (rc || business || start < 0 || stop < start) return -1;
        unsigned l = r->begin;
        for (; l < r->end; l += r->batch) {
            if (!invoke(r, rep, l, r->batch, r->hidden + l * DECODER_BLOCK_HIDDEN,
                        r->output + (l - r->begin) * DECODER_BLOCK_HIDDEN, "measured")) continue;
            if (l > r->begin) {
                if (emit(rep, "partial_y", r->output, l - r->begin, DECODER_BLOCK_HIDDEN))
                    fprintf(stderr, "partial output write failed\n");
            }
            return -1;
        }
        if (emit(rep, "y", r->output, r->end - r->begin, DECODER_BLOCK_HIDDEN)) return -1;
        if (r->next) {
            if (read_kv(r, l, r->initial_key, r->initial_value) ||
                invoke(r, rep, l, 1, r->next, r->output, "next") ||
                emit(rep, "next_y", r->output, 1, DECODER_BLOCK_HIDDEN)) return -1;
            ++l;
        }
        if (read_kv(r, l, r->key, r->value)) return -1;
        const size_t preserved = (r->next ? r->end : r->begin) * DECODER_BLOCK_KV;
        if (preserved && (memcmp(r->key, r->initial_key, preserved * 4) ||
                          memcmp(r->value, r->initial_value, preserved * 4))) {
            fprintf(stderr, "KV prefix changed in rep %u\n", rep);
            return -1;
        }
        if (emit(rep, "k", r->key + r->begin * DECODER_BLOCK_KV, l - r->begin, DECODER_BLOCK_KV) ||
            emit(rep, "v", r->value + r->begin * DECODER_BLOCK_KV, l - r->begin, DECODER_BLOCK_KV)) return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[2], "smoke") && strcmp(argv[2], "formal"))) {
        fprintf(stderr, "usage: decoder_block_host short|long|prefill smoke|formal\n");
        return 2;
    }
    struct run r = {0};
    const char *hidden = "../hidden_short.f32";
    r.end = DECODER_BLOCK_BATCH;
    r.batch = 1;
    if (!strcmp(argv[1], "long")) {
        hidden = "../hidden_long.f32";
        r.begin = 3968;
        r.end = DECODER_BLOCK_CAPACITY;
    } else if (!strcmp(argv[1], "prefill")) {
        r.batch = DECODER_BLOCK_BATCH;
        r.next = read_exact("../hidden_next.f32", DECODER_BLOCK_HIDDEN * 4);
        if (!r.next) return 1;
    } else if (strcmp(argv[1], "short")) {
        fprintf(stderr, "invalid scene\n");
        return 2;
    }
    int ok = 0, opened = 0;
    const int64_t setup_start = now();
    void *w = read_exact("../weights.bin", DECODER_BLOCK_WEIGHT_BYTES);
    void *c = read_exact("../constants.bin", DECODER_BLOCK_CONSTANT_BYTES);
    r.hidden = read_exact(hidden, (size_t)r.end * DECODER_BLOCK_HIDDEN * 4);
    r.input = malloc(r.batch * DECODER_BLOCK_HIDDEN * 4);
    r.stage = malloc(r.batch * DECODER_BLOCK_HIDDEN * 4);
    r.output = malloc((r.end - r.begin) * DECODER_BLOCK_HIDDEN * 4);
    r.key = malloc((r.end + !!r.next) * DECODER_BLOCK_KV * 4);
    r.value = malloc((r.end + !!r.next) * DECODER_BLOCK_KV * 4);
    const unsigned preserved_rows = r.next ? r.end : r.begin;
    r.initial_key = preserved_rows ? malloc(preserved_rows * DECODER_BLOCK_KV * 4) : NULL;
    r.initial_value = preserved_rows ? malloc(preserved_rows * DECODER_BLOCK_KV * 4) : NULL;
    r.trace = fopen("steps.tsv", "wx");
    if (!w || !c || !r.hidden || !r.input || !r.stage || !r.output || !r.key || !r.value ||
        (preserved_rows && (!r.initial_key || !r.initial_value)) || !r.trace) goto done;
    fprintf(r.trace, "phase\trep\tL\tT\tstart_ns\tend_ns\ttransport\tstatus\tmagic\tbackend\tworkers\tlength\tok\n");
    struct remote_rpc_control_unsigned_module ctl = {CDSP_DOMAIN_ID, 1};
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &ctl, sizeof(ctl));
    fprintf(stderr, "unsigned rc=%d\n", rc);
    if (rc) goto done;
    rc = qcs_decoder_block_open(qcs_decoder_block_URI CDSP_DOMAIN, &r.handle);
    fprintf(stderr, "open rc=%d\n", rc);
    if (rc) goto done;
    opened = 1;
    int business = -1;
    rc = qcs_decoder_block_load(r.handle, w, DECODER_BLOCK_WEIGHT_BYTES, c, DECODER_BLOCK_CONSTANT_BYTES, &business);
    const int64_t setup_end = now();
    fprintf(stderr, "load rc=%d status=%d setup_ns=%" PRId64 "\n", rc, business, setup_end - setup_start);
    if (rc || business || setup_start < 0 || setup_end < setup_start) goto done;
    ok = !collect(&r, !strcmp(argv[2], "formal") ? 6 : 1);
done:
    if (opened && qcs_decoder_block_close(r.handle)) {
        fprintf(stderr, "close failed\n");
        ok = 0;
    }
    if (r.trace && fclose(r.trace)) ok = 0;
    free(r.initial_value); free(r.initial_key); free(r.value); free(r.key);
    free(r.output); free(r.stage); free(r.input); free((void *)r.hidden); free(c); free(w); free((void *)r.next);
    return ok ? 0 : 1;
}
