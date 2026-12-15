// Fixed-route host: short runs 0..512 from an empty history, long runs 3968..4096 after writing the archived
// initial KV. Outputs are U16 codes; K and V hold only the rows produced by the scene.
#define _POSIX_C_SOURCE 200809L
#include "decoder_block.h"
#include "fixed_call.h"
#include "fixed_profile.h"
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) || defined(DECODER_BLOCK_FIXED_NEXT_DUMP)
#include "fixed_prefill.h"
#endif
#include "qcs_decoder_block.h"
#include <remote.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { PREFIX_ROWS = 3968, SHORT_ROWS = 512 };

static void *read_file(const char *path, size_t size, size_t *found) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    void *bytes = NULL;
    long length = -1;
    if (!fseek(f, 0, SEEK_END)) length = ftell(f);
    if (length > 0 && (!size || (size_t)length == size) && !fseek(f, 0, SEEK_SET)) bytes = malloc((size_t)length);
    if (bytes && fread(bytes, 1, (size_t)length, f) != (size_t)length) {
        free(bytes);
        bytes = NULL;
    }
    if (!bytes) fprintf(stderr, "bad input %s\n", path);
    else if (found) *found = (size_t)length;
    fclose(f);
    return bytes;
}

static int64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) return -1;
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static int emit(unsigned rep, const char *tensor, const uint16_t *codes, size_t count) {
    char path[64];
    snprintf(path, sizeof(path), "rep%u.%s.u16", rep, tensor);
    FILE *f = fopen(path, "wbx");
    if (!f) { perror(path); return -1; }
    const int failed = fwrite(codes, 2, count, f) != count;
    return fclose(f) || failed ? -1 : 0;
}

static int trace_call(FILE *trace, unsigned rep, unsigned length, unsigned rows, int64_t start, int64_t stop,
                      int transport, const struct decoder_block_response *reply, int valid) {
    fprintf(trace, "measured\t%u\t%u\t%u\t%" PRId64 "\t%" PRId64 "\t%d\t%u\t%u\t%u\t%u\t%u\t%d\n",
            rep, length, rows, start, stop, transport, reply->status, reply->magic, reply->backend, reply->workers,
            reply->length, valid && start >= 0 && stop > start);
    return fflush(trace) || !valid || start < 0 || stop <= start ? -1 : 0;
}

struct run {
    remote_handle64 handle;
    const float *hidden;
    const uint16_t *prefix_k, *prefix_v;
    uint16_t *output, *key, *value;
    FILE *trace;
    unsigned begin, end;
};

static int step(struct run *r, unsigned rep, unsigned l) {
    struct decoder_block_response reply;
    uint16_t stage[DECODER_BLOCK_HIDDEN];
    float input[DECODER_BLOCK_HIDDEN];
    int transport = -1;
    const int64_t start = now();
    memcpy(input, r->hidden + (size_t)l * DECODER_BLOCK_HIDDEN, sizeof(input));
    const int valid = decoder_block_fixed_call(r->handle, l, input, stage,
                                               r->output + (size_t)(l - r->begin) * DECODER_BLOCK_HIDDEN, &reply,
                                               &transport);
    const int64_t stop = now();
    const int traced = trace_call(r->trace, rep, l, 1, start, stop, transport, &reply, valid);
#ifdef DECODER_BLOCK_PROFILE
    static FILE *profile;
    if (!profile && (profile = fopen("profile.tsv", "wx"))) {
        fprintf(profile, "rep\tL");
#define NAME(segment) fprintf(profile, "\t%s", #segment);
        FIXED_SEGMENTS(NAME)
#undef NAME
        fputc('\n', profile);
    }
    if (!profile) return -1;
    fprintf(profile, "%u\t%u", rep, l);
    for (int i = 0; i < FIXED_SEGMENT_COUNT; ++i) fprintf(profile, "\t%" PRIu64, reply.ticks[i]);
    fputc('\n', profile);
    if (fflush(profile)) return -1;
#endif
    if (traced) {
        fprintf(stderr, "call failed rep=%u L=%u transport=%d business=%u\n", rep, l, transport, reply.status);
        return -1;
    }
    return 0;
}

static int collect_prefill(remote_handle64 handle, const float *hidden, const float *hidden_next,
                           uint16_t *output, uint16_t *output_next, uint16_t *key, uint16_t *value,
                           FILE *trace, unsigned repeats) {
    const size_t hidden_codes = (size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_HIDDEN;
    const size_t prefill_kv_codes = (size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_KV;
    const size_t total_kv_codes = (size_t)(DECODER_BLOCK_BATCH + 1) * DECODER_BLOCK_KV;
    uint16_t *stage = malloc(hidden_codes * sizeof(*stage));
    uint16_t *stage_next = malloc((size_t)DECODER_BLOCK_HIDDEN * sizeof(*stage_next));
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) || defined(DECODER_BLOCK_FIXED_NEXT_DUMP)
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
    uint16_t *dump = malloc((size_t)FIXED_NEXT_DUMP_CODES * sizeof(*dump));
#else
    uint16_t *dump = malloc((size_t)FIXED_T512_DUMP_CODES * sizeof(*dump));
#endif
#else
    uint16_t *dump = NULL;
#endif
    if (!stage || !stage_next
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) || defined(DECODER_BLOCK_FIXED_NEXT_DUMP)
        || !dump
#endif
    ) { free(dump); free(stage_next); free(stage); return -1; }
    for (unsigned rep = 0; rep < repeats; ++rep) {
        int status = -1;
        if (qcs_decoder_block_truncate(handle, 0, &status) || status) {
            fprintf(stderr, "prefill reset failed rep=%u status=%d\n", rep, status);
            free(dump); free(stage_next); free(stage); return -1;
        }
        struct decoder_block_response reply;
        int transport = -1;
        int64_t start = now();
        int valid = decoder_block_fixed_batch_call(handle, 0, DECODER_BLOCK_BATCH, hidden, stage, output,
                                                   &reply, &transport);
        int64_t stop = now();
        if (trace_call(trace, rep, 0, DECODER_BLOCK_BATCH, start, stop, transport, &reply, valid)) {
            fprintf(stderr, "prefill call failed rep=%u transport=%d business=%u\n", rep, transport, reply.status);
            free(dump); free(stage_next); free(stage); return -1;
        }
        transport = -1;
        start = now();
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
        memset(&reply, 0, sizeof(reply));
        memset(stage_next, 0xff, (size_t)DECODER_BLOCK_HIDDEN * sizeof(*stage_next));
        transport = qcs_decoder_block_run(handle, DECODER_BLOCK_BATCH, 1,
                                          (const unsigned char *)hidden_next,
                                          (int)((size_t)DECODER_BLOCK_HIDDEN * sizeof(*hidden_next)),
                                          (unsigned char *)stage_next,
                                          (int)((size_t)DECODER_BLOCK_HIDDEN * sizeof(*stage_next)),
                                          (unsigned char *)&reply, sizeof(reply));
        valid = !transport && reply.magic == DECODER_BLOCK_MAGIC && reply.version == DECODER_BLOCK_VERSION &&
                reply.status == DECODER_BLOCK_DIAGNOSTIC_STOP && reply.length == DECODER_BLOCK_BATCH;
#else
        valid = decoder_block_fixed_batch_call(handle, DECODER_BLOCK_BATCH, 1, hidden_next, stage_next, output_next,
                                               &reply, &transport);
#endif
        stop = now();
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
        if (!valid || start < 0 || stop <= start) {
            fprintf(stderr, "next diagnostic failed rep=%u transport=%d business=%u length=%u\n",
                    rep, transport, reply.status, reply.length);
            free(dump); free(stage_next); free(stage); return -1;
        }
#else
        if (trace_call(trace, rep, DECODER_BLOCK_BATCH, 1, start, stop, transport, &reply, valid)) {
            fprintf(stderr, "next call failed rep=%u transport=%d business=%u\n", rep, transport, reply.status);
            free(dump); free(stage_next); free(stage); return -1;
        }
#endif
        memset(key, 0xff, total_kv_codes * sizeof(*key));
        memset(value, 0xff, total_kv_codes * sizeof(*value));
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
        const size_t committed_kv_codes = prefill_kv_codes;
        const int committed_length = DECODER_BLOCK_BATCH;
#else
        const size_t committed_kv_codes = total_kv_codes;
        const int committed_length = DECODER_BLOCK_BATCH + 1;
#endif
        if (qcs_decoder_block_read_kv(handle, committed_length, (unsigned char *)key,
                                      (int)(committed_kv_codes * sizeof(*key)), (unsigned char *)value,
                                      (int)(committed_kv_codes * sizeof(*value)))) {
            fprintf(stderr, "prefill KV readback failed rep=%u\n", rep);
            free(dump); free(stage_next); free(stage); return -1;
        }
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
        if (qcs_decoder_block_read_dump(handle, (unsigned char *)dump,
                                        (int)((size_t)FIXED_T512_DUMP_CODES * sizeof(*dump))) ||
            emit(rep, "prefill." FIXED_T512_DUMP_NAME, dump, FIXED_T512_DUMP_CODES)) {
            fprintf(stderr, "prefill dump readback failed rep=%u tensor=%s\n", rep, FIXED_T512_DUMP_NAME);
            free(dump); free(stage_next); free(stage); return -1;
        }
#endif
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
        if (qcs_decoder_block_read_dump(handle, (unsigned char *)dump,
                                        (int)((size_t)FIXED_NEXT_DUMP_CODES * sizeof(*dump))) ||
            emit(rep, "next." FIXED_NEXT_DUMP_NAME, dump, FIXED_NEXT_DUMP_CODES)) {
            fprintf(stderr, "next dump readback failed rep=%u tensor=%s\n", rep, FIXED_NEXT_DUMP_NAME);
            free(dump); free(stage_next); free(stage); return -1;
        }
#endif
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) || defined(DECODER_BLOCK_FIXED_NEXT_DUMP)
#define FINAL_NAME(name) "final." name
#else
#define FINAL_NAME(name) name
#endif
        if (emit(rep, FINAL_NAME("prefill.hidden_out"), output, hidden_codes) ||
            emit(rep, FINAL_NAME("prefill.k"), key, prefill_kv_codes) ||
            emit(rep, FINAL_NAME("prefill.v"), value, prefill_kv_codes)
#ifndef DECODER_BLOCK_FIXED_NEXT_DUMP
            ||
            emit(rep, FINAL_NAME("next.hidden_out"), output_next, DECODER_BLOCK_HIDDEN) ||
            emit(rep, FINAL_NAME("next.k"), key + prefill_kv_codes, DECODER_BLOCK_KV) ||
            emit(rep, FINAL_NAME("next.v"), value + prefill_kv_codes, DECODER_BLOCK_KV)
#endif
            ) {
            free(dump); free(stage_next); free(stage); return -1;
        }
#undef FINAL_NAME
    }
    free(dump);
    free(stage_next);
    free(stage);
    return 0;
}

static int collect(struct run *r, unsigned repeats) {
    const size_t prefix = (size_t)r->begin * DECODER_BLOCK_KV, produced = (size_t)(r->end - r->begin) * DECODER_BLOCK_KV;
    for (unsigned rep = 0; rep < repeats; ++rep) {
        int status = -1;
        // Every repetition starts from the same history.
        const int rc = r->begin
                           ? qcs_decoder_block_write_kv(r->handle, r->begin, (const unsigned char *)r->prefix_k,
                                                        prefix * 2, (const unsigned char *)r->prefix_v, prefix * 2,
                                                        &status)
                           : qcs_decoder_block_truncate(r->handle, 0, &status);
        if (rc || status) {
            fprintf(stderr, "reset failed rep=%u transport=%d status=%d\n", rep, rc, status);
            return -1;
        }
        for (unsigned l = r->begin; l < r->end; ++l)
            if (step(r, rep, l)) return -1;
        const size_t total = prefix + produced;
        memset(r->key, 0xff, total * 2);
        memset(r->value, 0xff, total * 2);
        if (qcs_decoder_block_read_kv(r->handle, r->end, (unsigned char *)r->key, total * 2,
                                      (unsigned char *)r->value, total * 2)) {
            fprintf(stderr, "KV readback failed rep=%u\n", rep);
            return -1;
        }
        if (prefix && (memcmp(r->key, r->prefix_k, prefix * 2) || memcmp(r->value, r->prefix_v, prefix * 2))) {
            fprintf(stderr, "KV prefix changed in rep %u\n", rep);
            return -1;
        }
        if (emit(rep, "hidden_out", r->output, (size_t)(r->end - r->begin) * DECODER_BLOCK_HIDDEN) ||
            emit(rep, "k", r->key + prefix, produced) || emit(rep, "v", r->value + prefix, produced))
            return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "short") && strcmp(argv[1], "long") && strcmp(argv[1], "prefill")) ||
        (strcmp(argv[2], "smoke") && strcmp(argv[2], "formal"))) {
        fprintf(stderr, "usage: decoder_block_host short|long|prefill smoke|formal\n");
        return 2;
    }
    const int is_long = !strcmp(argv[1], "long");
    const int is_prefill = !strcmp(argv[1], "prefill");
    struct run r = {0};
    r.begin = is_long ? PREFIX_ROWS : 0;
    r.end = is_long ? DECODER_BLOCK_CAPACITY : SHORT_ROWS;
    int ok = 0, opened = 0;
    size_t profile_bytes = 0;
    void *w = read_file("../fixed_weights.bin", DECODER_BLOCK_WEIGHT_BYTES, NULL);
    void *p = read_file(is_prefill ? "../fixed_t512.bin" : is_long ? "../fixed_c4096.bin" : "../fixed_c512.bin",
                        0, &profile_bytes);
    void *hidden = read_file(is_long ? "../hidden_long.f32" : "../hidden_short.f32",
                             (size_t)r.end * DECODER_BLOCK_HIDDEN * 4, NULL);
    void *hidden_next = is_prefill ? read_file("../hidden_next.f32", (size_t)DECODER_BLOCK_HIDDEN * 4, NULL) : NULL;
    void *prefix_k = NULL, *prefix_v = NULL;
    if (is_long) {
        prefix_k = read_file("../fixed_prefix_k.u16", (size_t)PREFIX_ROWS * DECODER_BLOCK_KV * 2, NULL);
        prefix_v = read_file("../fixed_prefix_v.u16", (size_t)PREFIX_ROWS * DECODER_BLOCK_KV * 2, NULL);
    }
    r.hidden = hidden;
    r.prefix_k = prefix_k;
    r.prefix_v = prefix_v;
    uint16_t *output_next = is_prefill ? malloc((size_t)DECODER_BLOCK_HIDDEN * 2) : NULL;
    r.output = malloc((size_t)(r.end - r.begin) * DECODER_BLOCK_HIDDEN * 2);
    const size_t kv_rows = is_prefill ? DECODER_BLOCK_BATCH + 1 : r.end;
    r.key = malloc(kv_rows * DECODER_BLOCK_KV * 2);
    r.value = malloc(kv_rows * DECODER_BLOCK_KV * 2);
    r.trace = fopen("steps.tsv", "wx");
    if (!w || !p || !hidden || (is_prefill && (!hidden_next || !output_next)) ||
        (is_long && (!prefix_k || !prefix_v)) || !r.output || !r.key || !r.value || !r.trace)
        goto done;
    fprintf(r.trace, "phase\trep\tL\tT\tstart_ns\tend_ns\ttransport\tstatus\tmagic\tbackend\tworkers\tlength\tok\n");
    struct remote_rpc_control_unsigned_module ctl = {CDSP_DOMAIN_ID, 1};
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &ctl, sizeof(ctl));
    fprintf(stderr, "unsigned rc=%d\n", rc);
    if (rc) goto done;
    rc = qcs_decoder_block_open(qcs_decoder_block_URI CDSP_DOMAIN, &r.handle);
    fprintf(stderr, "open rc=%d\n", rc);
    if (rc) goto done;
    opened = 1;
    int status = -1;
    rc = qcs_decoder_block_load(r.handle, w, DECODER_BLOCK_WEIGHT_BYTES, p, profile_bytes, &status);
    fprintf(stderr, "load rc=%d status=%d\n", rc, status);
    if (rc || status) goto done;
    const unsigned repeats = !strcmp(argv[2], "formal") ? 6 : 1;
    ok = is_prefill ? !collect_prefill(r.handle, hidden, hidden_next, r.output, output_next, r.key, r.value,
                                      r.trace, repeats)
                    : !collect(&r, repeats);
done:
    if (opened && qcs_decoder_block_close(r.handle)) {
        fprintf(stderr, "close failed\n");
        ok = 0;
    }
    if (r.trace && fclose(r.trace)) ok = 0;
    free(r.value); free(r.key); free(r.output); free(output_next);
    free(prefix_v); free(prefix_k); free(hidden_next); free(hidden); free(p); free(w);
    return ok ? 0 : 1;
}
