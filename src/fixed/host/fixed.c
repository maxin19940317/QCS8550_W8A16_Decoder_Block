// Fixed-route host: short runs 0..512 from an empty history, long runs 3968..4096 after writing the archived
// initial KV. Outputs are U16 codes; K and V hold only the rows produced by the scene.
#define _POSIX_C_SOURCE 200809L
#include "decoder_block.h"
#include "fixed_call.h"
#include "fixed_profile.h"
#ifdef DECODER_BLOCK_FIXED_T512_MEMORY_TRACE
#include "fixed_memory_trace.h"
#endif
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
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
    static FILE *rms;
    if (!rms) {
        rms = fopen("rms.tsv", "wx");
        if (!rms) return -1;
        fprintf(rms, "rep\tL\tT\trms_index\tworker\trows\twhole_rows\tfallback_lanes\texact_roots\troot_ticks\tfallback_ticks\tworker_ticks\thelper_calls\tempty_helpers\tskipped_helpers\tinspected_lanes\n");
    }
    for (int stage = 0; stage < 2; ++stage) for (int i = 0; i < 4; ++i) {
        const struct decoder_fixed_rms_sample *s = &reply->rms[stage][i];
        fprintf(rms, "%u\t%u\t%u\t%d\t%d\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\n",
                rep, length, rows, stage, i, s->rows, s->whole_rows, s->fallback_lanes, s->exact_roots,
                s->root_ticks, s->fallback_ticks, s->worker_ticks, s->helper_calls, s->empty_helpers,
                s->skipped_helpers, s->inspected_lanes);
    }
    if (fflush(rms)) return -1;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
    static FILE *swiglu;
    if (!swiglu) {
        swiglu = fopen("swiglu.tsv", "wx");
        if (!swiglu) return -1;
        fprintf(swiglu, "rep\tL\tT\tworker\tlookup_ticks\tmath_ticks\tfallback_ticks\tsamples\trejected_blocks\n");
    }
    for (int i = 0; i < 4; ++i) {
        const struct decoder_fixed_swiglu_sample *s = &reply->swiglu[i];
        fprintf(swiglu, "%u\t%u\t%u\t%d\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\n",
                rep, length, rows, i, s->lookup_ticks, s->math_ticks, s->fallback_ticks, s->samples, s->rejected_blocks);
    }
    if (fflush(swiglu)) return -1;
#endif
#ifdef DECODER_BLOCK_FIXED_RUNTIME_DIAGNOSTICS
    static FILE *runtime;
    if (!runtime) {
        runtime = fopen("runtime.tsv", "wx");
        if (!runtime) return -1;
        fprintf(runtime, "rep\tL\tT\tboundary\tqtimer\tpcycles\tq6_hz\thmx_hz\tdcvs_enabled\tq6_rc\thmx_rc\tdcvs_rc\tstack_base\tstack_size\tstack_base_rc\tstack_size_rc\tattr_stack_addr\tattr_stack_size\tattr_rc\tvtcm_plan_bytes\tvtcm_total_bytes\tvtcm_avail_bytes\tvtcm_query_rc\n");
    }
    for (int i = 0; i < 2; ++i) {
        const struct decoder_fixed_runtime_sample *sample = &reply->runtime[i];
        fprintf(runtime, "%u\t%u\t%u\t%d\t%" PRIu64 "\t%" PRIu64 "\t%u\t%u\t%u\t%d\t%d\t%d\t%u\t%u\t%d\t%d\t%u\t%u\t%d\t%u\t%u\t%u\t%d\n",
                rep, length, rows, i, sample->qtimer, sample->pcycles, sample->q6_hz, sample->hmx_hz,
                sample->dcvs_enabled, sample->q6_rc, sample->hmx_rc, sample->dcvs_rc,
                sample->stack_base, sample->stack_size, sample->stack_base_rc, sample->stack_size_rc,
                sample->attr_stack_addr, sample->attr_stack_size, sample->attr_rc,
                sample->vtcm_plan_bytes, sample->vtcm_total_bytes, sample->vtcm_avail_bytes, sample->vtcm_query_rc);
    }
    if (fflush(runtime)) return -1;
#endif
    fprintf(trace, "measured\t%u\t%u\t%u\t%" PRId64 "\t%" PRId64 "\t%d\t%u\t%u\t%u\t%u\t%u\t%d\n",
            rep, length, rows, start, stop, transport, reply->status, reply->magic, reply->backend, reply->workers,
            reply->length, valid && start >= 0 && stop > start);
    return fflush(trace) || !valid || start < 0 || stop <= start ? -1 : 0;
}

struct run {
    struct decoder_block_fixed_client client;
    const float *hidden;
    const uint16_t *prefix_k, *prefix_v;
    uint16_t *output, *key, *value;
    FILE *trace;
    unsigned begin, end;
};

#ifdef DECODER_BLOCK_PROFILE
static int write_profile(unsigned rep, unsigned length, const struct decoder_block_response *reply) {
    static FILE *profile;
    if (!profile && (profile = fopen("profile.tsv", "wx"))) {
        fprintf(profile, "rep\tL");
#define NAME(segment) fprintf(profile, "\t%s", #segment);
        FIXED_SEGMENTS(NAME)
#undef NAME
        fputc('\n', profile);
    }
    if (!profile) return -1;
    fprintf(profile, "%u\t%u", rep, length);
    for (int i = 0; i < FIXED_SEGMENT_COUNT; ++i) fprintf(profile, "\t%" PRIu64, reply->ticks[i]);
    fputc('\n', profile);
    return fflush(profile) ? -1 : 0;
}
#endif

#ifdef DECODER_BLOCK_FIXED_T512_MEMORY_TRACE
static int write_memory_trace(unsigned rep, const struct decoder_block_response *reply) {
    static FILE *file;
    if (!file) {
        file = fopen("memory-stages.tsv", "wx");
        if (!file || fprintf(file, "rep\ttile\tstage\tstart_tick\tend_tick\tactivation_write\tweight_write\treadback\n") < 0)
            return -1;
    }
    return fixed_write_memory_trace(file, rep, &reply->memory);
}
#endif

static int step(struct run *r, unsigned rep, unsigned l) {
    struct decoder_block_response reply;
    uint16_t stage[DECODER_BLOCK_HIDDEN];
    float input[DECODER_BLOCK_HIDDEN];
    int transport = -1;
    const int64_t start = now();
    memcpy(input, r->hidden + (size_t)l * DECODER_BLOCK_HIDDEN, sizeof(input));
    const enum decoder_block_fixed_call_outcome outcome =
        (r->client.length == l)
            ? decoder_block_fixed_client_batch_call(&r->client, 1, input, stage,
                                                    r->output + (size_t)(l - r->begin) * DECODER_BLOCK_HIDDEN,
                                                    &reply, &transport)
            : DECODER_BLOCK_FIXED_CALL_LOCAL_INVALID;
    const int valid = outcome == DECODER_BLOCK_FIXED_CALL_OK;
    const int64_t stop = now();
    const int traced = trace_call(r->trace, rep, l, 1, start, stop, transport, &reply, valid);
#ifdef DECODER_BLOCK_PROFILE
    if (write_profile(rep, l, &reply)) return -1;
#endif
    if (traced) {
        fprintf(stderr, "call failed rep=%u L=%u outcome=%d poisoned=%d transport=%d business=%u\n",
                rep, l, (int)outcome, r->client.poisoned, transport, reply.status);
        return -1;
    }
    return 0;
}

static int collect_prefill(struct decoder_block_fixed_client *client, const float *hidden, const float *hidden_next,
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
        if (decoder_block_fixed_client_truncate(client, 0, &status)) {
            fprintf(stderr, "prefill reset failed rep=%u status=%d poisoned=%d\n", rep, status, client->poisoned);
            free(dump); free(stage_next); free(stage); return -1;
        }
        struct decoder_block_response reply;
        int transport = -1;
        int64_t start = now();
        enum decoder_block_fixed_call_outcome outcome =
            decoder_block_fixed_client_batch_call(client, DECODER_BLOCK_BATCH, hidden, stage, output,
                                                  &reply, &transport);
        int valid = outcome == DECODER_BLOCK_FIXED_CALL_OK;
        int64_t stop = now();
        if (trace_call(trace, rep, 0, DECODER_BLOCK_BATCH, start, stop, transport, &reply, valid)) {
            fprintf(stderr, "prefill call failed rep=%u outcome=%d poisoned=%d transport=%d business=%u\n",
                    rep, (int)outcome, client->poisoned, transport, reply.status);
            free(dump); free(stage_next); free(stage); return -1;
        }
#ifdef DECODER_BLOCK_PROFILE
        if (write_profile(rep, 0, &reply)) {
            free(dump); free(stage_next); free(stage); return -1;
        }
#endif
#ifdef DECODER_BLOCK_FIXED_T512_MEMORY_TRACE
        if (write_memory_trace(rep, &reply)) {
            fprintf(stderr, "invalid or unwritable memory trace rep=%u\n", rep);
            free(dump); free(stage_next); free(stage); return -1;
        }
#endif
        transport = -1;
        start = now();
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
        outcome = decoder_block_fixed_client_batch_call(client, 1, hidden_next, stage_next, output_next,
                                                        &reply, &transport);
        valid = outcome == DECODER_BLOCK_FIXED_CALL_REJECTED && reply.status == DECODER_BLOCK_DIAGNOSTIC_STOP &&
                reply.length == DECODER_BLOCK_BATCH;
#else
        outcome = decoder_block_fixed_client_batch_call(client, 1, hidden_next, stage_next, output_next,
                                                        &reply, &transport);
        valid = outcome == DECODER_BLOCK_FIXED_CALL_OK;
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
        if (decoder_block_fixed_client_read_kv(client, committed_length, (unsigned char *)key,
                                       (int)(committed_kv_codes * sizeof(*key)), (unsigned char *)value,
                                       (int)(committed_kv_codes * sizeof(*value)))) {
            fprintf(stderr, "prefill KV readback failed rep=%u\n", rep);
            free(dump); free(stage_next); free(stage); return -1;
        }
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
        if (qcs_decoder_block_read_dump(client->handle, (unsigned char *)dump,
                                        (int)((size_t)FIXED_T512_DUMP_CODES * sizeof(*dump))) ||
            emit(rep, "prefill." FIXED_T512_DUMP_NAME, dump, FIXED_T512_DUMP_CODES)) {
            fprintf(stderr, "prefill dump readback failed rep=%u tensor=%s\n", rep, FIXED_T512_DUMP_NAME);
            free(dump); free(stage_next); free(stage); return -1;
        }
#endif
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
        if (qcs_decoder_block_read_dump(client->handle, (unsigned char *)dump,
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
                           ? decoder_block_fixed_client_write_kv(&r->client, r->begin,
                                                                 (const unsigned char *)r->prefix_k,
                                                                 (int)(prefix * 2),
                                                                 (const unsigned char *)r->prefix_v,
                                                                 (int)(prefix * 2), &status)
                           : decoder_block_fixed_client_truncate(&r->client, 0, &status);
        if (rc) {
            fprintf(stderr, "reset failed rep=%u rc=%d status=%d poisoned=%d\n", rep, rc, status, r->client.poisoned);
            return -1;
        }
        for (unsigned l = r->begin; l < r->end; ++l)
            if (step(r, rep, l)) return -1;
        const size_t total = prefix + produced;
        memset(r->key, 0xff, total * 2);
        memset(r->value, 0xff, total * 2);
        if (decoder_block_fixed_client_read_kv(&r->client, (int)r->end, (unsigned char *)r->key, (int)(total * 2),
                                       (unsigned char *)r->value, (int)(total * 2))) {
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
    decoder_block_fixed_client_init(&r.client);
    r.begin = is_long ? PREFIX_ROWS : 0;
    r.end = is_long ? DECODER_BLOCK_CAPACITY : SHORT_ROWS;
    int ok = 0;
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
    rc = decoder_block_fixed_client_open(&r.client, qcs_decoder_block_URI CDSP_DOMAIN);
    fprintf(stderr, "open rc=%d\n", rc);
    if (rc) goto done;
#ifdef DECODER_BLOCK_FIXED_PERF_BURST
    const struct remote_rpc_control_latency latency = {RPC_PM_QOS, 100};
    rc = remote_handle64_control(r.client.handle, DSPRPC_CONTROL_LATENCY, (void *)&latency, sizeof(latency));
    fprintf(stderr, "rpc latency rc=%d\n", rc);
    if (rc) goto done;
#endif
    int status = -1;
    rc = decoder_block_fixed_client_load(&r.client, (const unsigned char *)w, DECODER_BLOCK_WEIGHT_BYTES,
                                         (const unsigned char *)p, (int)profile_bytes, &status);
    fprintf(stderr, "load rc=%d status=%d\n", rc, status);
    if (rc) goto done;
    const unsigned repeats = !strcmp(argv[2], "formal") ? 6 : 1;
    ok = is_prefill ? !collect_prefill(&r.client, hidden, hidden_next, r.output, output_next, r.key, r.value,
                                       r.trace, repeats)
                    : !collect(&r, repeats);
done:
    if (r.client.open && decoder_block_fixed_client_close_retry(&r.client, 3)) {
        fprintf(stderr, "close failed state=%d release=(%d,%d) close=%d\n",
                (int)r.client.state, r.client.last_release_rc, r.client.last_release_status,
                r.client.last_close_rc);
        ok = 0;
    }
    if (r.trace && fclose(r.trace)) ok = 0;
    free(r.value); free(r.key); free(r.output); free(output_next);
    free(prefix_v); free(prefix_k); free(hidden_next); free(hidden); free(p); free(w);
    return ok ? 0 : 1;
}
