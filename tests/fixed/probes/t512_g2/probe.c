#include "fixed_prefill_hmx.h"
#include "fixed_prefill_kernels.h"

#include <HAP_perf.h>
#include <HAP_power.h>
#include <qurt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { OPS = FIXED_PREFILL_OPS, ROWS = FIXED_PREFILL_ROWS, WORKERS = 4,
       STACK = 8192, REPS_DEFAULT = 5 };
#ifndef FIXED_G2_REPS
#define FIXED_G2_REPS REPS_DEFAULT
#endif

struct op_meta {
    uint32_t width, outputs;
    double input_scale;
    int32_t input_offset;
    uint32_t reserved0;
    double output_scale;
    int32_t output_offset;
    uint32_t reserved1;
};

struct meta {
    char magic[4];
    uint32_t version, ops, rows, reserved, alignment_pad;
    struct op_meta op[OPS];
    double silu_scale;
    int32_t silu_offset;
    uint32_t reserved2;
    double up_scale;
    int32_t up_offset;
    uint32_t reserved3;
    double product_scale;
    int32_t product_offset;
    uint32_t reserved4;
};

#ifdef FIXED_PREFILL_HMX_PROBE_CROP
static const int widths[OPS] = {128, 128, 128, 128, 128, 128, 128};
static const int outputs[OPS] = {32, 32, 32, 32, 32, 32, 32};
enum { SWIGLU_COUNT = 4096, MAX_PROJECTION_OUTPUTS = 32 };
#else
static const int widths[OPS] = {896, 896, 896, 896, 896, 896, 4864};
static const int outputs[OPS] = {896, 128, 128, 896, 4864, 4864, 896};
enum { SWIGLU_COUNT = ROWS * 4864, MAX_PROJECTION_OUTPUTS = 4864 };
#endif
static const char *const names[OPS] = {"q", "k", "v", "o", "gate", "up", "down"};

static void *aligned_buffer(size_t bytes) {
    void *p = memalign(128, bytes);
    if (p) memset(p, 0, bytes);
    return p;
}

static int path(char *out, size_t capacity, const char *root, const char *name, const char *suffix) {
    const int n = snprintf(out, capacity, "%s/%s%s", root, name, suffix);
    return n > 0 && (size_t)n < capacity ? 0 : -1;
}

static int read_exact(const char *name, void *data, size_t bytes) {
    FILE *file = fopen(name, "rb");
    if (!file) return -1;
    const int rc = fread(data, 1, bytes, file) != bytes || fgetc(file) != EOF;
    if (fclose(file)) return -1;
    return rc ? -1 : 0;
}

static unsigned compare_codes(const uint16_t *actual, const uint16_t *expected, size_t count,
                              const char *name, FILE *report) {
    unsigned different = 0;
    for (size_t i = 0; i < count; ++i)
        if (actual[i] != expected[i]) {
            if (!different) fprintf(report, "first_code_difference op=%s index=%zu actual=%u expected=%u\n",
                                    name, i, actual[i], expected[i]);
            ++different;
        }
    return different;
}

static unsigned compare_sums(const int64_t *actual, const int64_t *expected, size_t count,
                             const char *name, FILE *report) {
    unsigned different = 0;
    for (size_t i = 0; i < count; ++i)
        if (actual[i] != expected[i]) {
            if (!different)
                fprintf(report, "first_sum_difference op=%s index=%zu actual=%lld expected=%lld\n",
                        name, i, (long long)actual[i], (long long)expected[i]);
            ++different;
        }
    return different;
}

static int vote_turbo(void *client) {
    HAP_power_request_t request = {0};
    request.type = HAP_power_set_apptype;
    request.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if (HAP_power_set(client, &request)) return -1;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_DCVS_v3;
    request.dcvs_v3.set_dcvs_enable = 1;
    request.dcvs_v3.set_core_params = request.dcvs_v3.set_bus_params = 1;
    request.dcvs_v3.core_params.min_corner = request.dcvs_v3.core_params.max_corner =
        request.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO;
    request.dcvs_v3.bus_params.min_corner = request.dcvs_v3.bus_params.max_corner =
        request.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO;
    return HAP_power_set(client, &request);
}

enum job_kind { JOB_PROJECT, JOB_SWIGLU };
struct tail_job {
    enum job_kind kind;
    int part, workers, status;
    const int64_t *sums;
    const int32_t *row_sums;
    const float *scales;
    size_t rows, outputs, count;
    struct fixed_encoding input_encoding, silu, up_encoding, output_encoding;
    const uint16_t *gate, *up, *table;
    uint16_t *codes;
};

static void run_job(struct tail_job *job) {
    if (job->kind == JOB_PROJECT) {
        const size_t first = job->rows * (size_t)job->part / (size_t)job->workers;
        const size_t last = job->rows * (size_t)(job->part + 1) / (size_t)job->workers;
        job->status = fixed_prefill_project_codes(job->sums + first * job->outputs,
            job->row_sums, job->scales, last - first, job->outputs,
            job->input_encoding, job->output_encoding, job->codes + first * job->outputs);
    } else {
        const size_t first = job->count * (size_t)job->part / (size_t)job->workers;
        const size_t last = job->count * (size_t)(job->part + 1) / (size_t)job->workers;
        job->status = fixed_prefill_swiglu_hvx(job->gate + first, job->up + first, last - first,
            job->table, job->silu, job->up_encoding, job->output_encoding, job->codes + first);
    }
}

static void worker_main(void *arg) {
    run_job(arg);
    qurt_thread_exit(0);
}

static int dispatch(struct tail_job *base, int workers) {
    static uint8_t stacks[WORKERS - 1][STACK] __attribute__((aligned(128)));
    struct tail_job jobs[WORKERS];
    qurt_thread_t threads[WORKERS - 1];
    int created = 0, result = 0;
    if (workers != 1 && workers != WORKERS) return -1;
    for (int part = 0; part < workers; ++part) {
        jobs[part] = *base;
        jobs[part].part = part;
        jobs[part].workers = workers;
        jobs[part].status = -1;
    }
    const int priority = qurt_thread_get_priority(qurt_thread_get_id());
    for (int part = 1; part < workers; ++part) {
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_detachstate(&attr, QURT_THREAD_ATTR_CREATE_JOINABLE);
        qurt_thread_attr_set_stack_size(&attr, STACK);
        qurt_thread_attr_set_stack_addr(&attr, stacks[part - 1]);
        qurt_thread_attr_set_priority(&attr, priority);
        if (qurt_thread_create(&threads[part - 1], &attr, worker_main, &jobs[part])) {
            result = -1;
            break;
        }
        ++created;
    }
    run_job(&jobs[0]);
    for (int i = 0; i < created; ++i) {
        int status = -1;
        qurt_thread_join(threads[i], &status);
        if (status) result = -1;
    }
    if (created != workers - 1) result = -1;
    for (int part = 0; part <= created; ++part)
        if (jobs[part].status) result = -1;
    return result;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *report = fopen(argv[1], "w");
    const char *fixture = argv[2];
    char file[1024];
    struct meta meta;
    int8_t *weights[OPS] = {0};
    float *scales[OPS] = {0};
    int32_t *row_sums[OPS] = {0};
    int64_t *expected_sums[OPS] = {0};
    uint16_t *inputs[OPS] = {0}, *expected[OPS] = {0}, *actual = NULL;
    uint16_t *gate = NULL, *up = NULL, *table = NULL, *product_expected = NULL, *product = NULL;
    struct fixed_prefill_hmx *hmx = NULL;
    int rc = 1, locked = 0;
    unsigned power_client = 0;
    if (!report || path(file, sizeof file, fixture, "meta", ".bin") || read_exact(file, &meta, sizeof meta) ||
    memcmp(meta.magic, "G2FX", 4) || meta.version != 1 || meta.ops != OPS || meta.rows != ROWS ||
        meta.reserved || meta.alignment_pad) goto done;

    if (path(file, sizeof file, fixture, "fixed_weights", ".bin")) goto done;
    FILE *weight_file = fopen(file, "rb");
    if (!weight_file) goto done;
    for (int op = 0; op < OPS; ++op) {
        if (meta.op[op].width != (uint32_t)widths[op] || meta.op[op].outputs != (uint32_t)outputs[op]) goto done_weights;
        const size_t weight_count = (size_t)widths[op] * outputs[op];
        weights[op] = aligned_buffer(weight_count);
        scales[op] = aligned_buffer((size_t)outputs[op] * sizeof(*scales[op]));
        row_sums[op] = aligned_buffer((size_t)outputs[op] * sizeof(*row_sums[op]));
        inputs[op] = aligned_buffer((size_t)ROWS * widths[op] * sizeof(*inputs[op]));
        expected[op] = aligned_buffer((size_t)ROWS * outputs[op] * sizeof(*expected[op]));
        expected_sums[op] = aligned_buffer((size_t)ROWS * outputs[op] * sizeof(*expected_sums[op]));
        if (!weights[op] || !scales[op] || !row_sums[op] || !inputs[op] || !expected[op] || !expected_sums[op] ||
            fread(weights[op], 1, weight_count, weight_file) != weight_count ||
            fread(scales[op], sizeof(*scales[op]), outputs[op], weight_file) != (size_t)outputs[op]) goto done_weights;
        for (int n = 0; n < outputs[op]; ++n) {
            int32_t sum = 0;
            for (int k = 0; k < widths[op]; ++k) sum += weights[op][(size_t)n * widths[op] + k];
            row_sums[op][n] = sum;
        }
        if (path(file, sizeof file, fixture, names[op], ".input.u16") ||
            read_exact(file, inputs[op], (size_t)ROWS * widths[op] * sizeof(*inputs[op])) ||
            path(file, sizeof file, fixture, names[op], ".expected.u16") ||
            read_exact(file, expected[op], (size_t)ROWS * outputs[op] * sizeof(*expected[op])) ||
            path(file, sizeof file, fixture, names[op], ".expected.i64") ||
            read_exact(file, expected_sums[op], (size_t)ROWS * outputs[op] * sizeof(*expected_sums[op]))) goto done_weights;
    }
    if (fgetc(weight_file) != EOF || fclose(weight_file)) { weight_file = NULL; goto done; }
    weight_file = NULL;

    const size_t ffn_count = SWIGLU_COUNT;
    gate = aligned_buffer(ffn_count * sizeof(*gate));
    up = aligned_buffer(ffn_count * sizeof(*up));
    product_expected = aligned_buffer(ffn_count * sizeof(*product_expected));
    product = aligned_buffer(ffn_count * sizeof(*product));
    table = aligned_buffer((size_t)65536 * sizeof(*table));
    actual = aligned_buffer((size_t)ROWS * MAX_PROJECTION_OUTPUTS * sizeof(*actual));
    if (!gate || !up || !product_expected || !product || !table || !actual) goto done;
    if (path(file, sizeof file, fixture, "swiglu_gate", ".u16") || read_exact(file, gate, ffn_count * 2) ||
        path(file, sizeof file, fixture, "swiglu_up", ".u16") || read_exact(file, up, ffn_count * 2) ||
        path(file, sizeof file, fixture, "swiglu_product", ".u16") || read_exact(file, product_expected, ffn_count * 2) ||
        path(file, sizeof file, fixture, "silu_table", ".u16") || read_exact(file, table, (size_t)65536 * 2)) goto done;

    const int8_t *weight_ptrs[OPS];
    for (int op = 0; op < OPS; ++op) weight_ptrs[op] = weights[op];
    if (vote_turbo(&power_client) || fixed_prefill_hmx_create(weight_ptrs, widths, outputs, OPS, &hmx) ||
        fixed_prefill_hmx_lock(hmx)) goto done;
    locked = 1;
    rc = 0;
    for (int arm = 0; arm < 2; ++arm) {
        const int workers = arm ? WORKERS : 1;
        unsigned sum_bad = 0, code_bad = 0, swiglu_bad = 0;
        size_t sum_checked = 0, code_checked = 0;
        uint64_t samples[FIXED_G2_REPS];
        for (int pass = 0; pass <= FIXED_G2_REPS; ++pass) {
            const uint64_t started = HAP_perf_get_qtimer_count();
            for (int op = 0; op < OPS; ++op) {
                const int64_t *sums = NULL;
                if (fixed_prefill_hmx_project(hmx, op, inputs[op], ROWS, &sums)) goto done;
                const struct fixed_encoding in = {meta.op[op].input_scale, meta.op[op].input_offset};
                const struct fixed_encoding out = {meta.op[op].output_scale, meta.op[op].output_offset};
                struct tail_job job = {.kind = JOB_PROJECT, .sums = sums, .row_sums = row_sums[op],
                    .scales = scales[op], .rows = ROWS, .outputs = (size_t)outputs[op],
                    .input_encoding = in, .output_encoding = out, .codes = actual};
                if (dispatch(&job, workers)) goto done;
                if (!pass) {
                    const size_t count = (size_t)ROWS * outputs[op];
                    sum_bad += compare_sums(sums, expected_sums[op], count, names[op], report);
                    code_bad += compare_codes(actual, expected[op], count, names[op], report);
                    sum_checked += count;
                    code_checked += count;
                }
            }
            const struct fixed_encoding silu = {meta.silu_scale, meta.silu_offset};
            const struct fixed_encoding up_encoding = {meta.up_scale, meta.up_offset};
            const struct fixed_encoding product_encoding = {meta.product_scale, meta.product_offset};
            struct tail_job job = {.kind = JOB_SWIGLU, .count = ffn_count, .gate = gate, .up = up,
                .table = table, .silu = silu, .up_encoding = up_encoding,
                .output_encoding = product_encoding, .codes = product};
            if (dispatch(&job, workers)) goto done;
            if (!pass) swiglu_bad = compare_codes(product, product_expected, ffn_count, "swiglu", report);
            const uint64_t elapsed = HAP_perf_get_qtimer_count() - started;
            if (pass) samples[pass - 1] = elapsed;
            fprintf(report, "arm=%c workers=%d sample=%d ticks=%llu\n", arm ? 'B' : 'A', workers, pass,
                    (unsigned long long)elapsed);
            fflush(report);
        }
        const int arm_status = sum_bad || code_bad || swiglu_bad;
        rc |= arm_status;
        fprintf(report, "FIXED_T512_G2 arm=%c workers=%d status=%d sums_checked=%zu sum_bad=%u "
                "codes_checked=%zu code_bad=%u swiglu_checked=%zu swiglu_bad=%u reps=%d\n",
                arm ? 'B' : 'A', workers, arm_status, sum_checked, sum_bad, code_checked, code_bad,
                ffn_count, swiglu_bad, FIXED_G2_REPS);
        for (int i = 0; i < FIXED_G2_REPS; ++i)
            fprintf(report, "arm=%c workers=%d measured=%d ticks=%llu\n", arm ? 'B' : 'A', workers, i,
                    (unsigned long long)samples[i]);
    }
    fprintf(report, "FIXED_T512_G2 status=%d\n", rc);
    goto done;

done_weights:
    if (weight_file) fclose(weight_file);
done:
    if (locked) fixed_prefill_hmx_unlock(hmx);
    fixed_prefill_hmx_destroy(hmx);
    free(actual); free(product); free(product_expected); free(table); free(up); free(gate);
    for (int op = OPS - 1; op >= 0; --op) {
        free(expected_sums[op]); free(expected[op]); free(inputs[op]); free(row_sums[op]);
        free(scales[op]); free(weights[op]);
    }
    if (report) {
        if (rc && !locked) fprintf(report, "FIXED_T512_G2 status=%d setup_failed=1\n", rc);
        fclose(report);
    }
    return rc;
}
