#include "fixed_prefill_kernels.h"
#include "fixed_prefill_soa.h"
#include "fixed_project.h"
#include "fixed_prefill_hmx.h"

#include <math.h>
#ifndef FIXED_THREADS
#include <pthread.h>
#include <sched.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum { ALIGN = 128, WORKERS = 3, CHUNK = PROJ_PIPE_CHUNK_COLS };

struct pipeline_case {
    struct proj_pipeline_ctx pipe;
    const int32_t *blocks;
    size_t outputs;
};

static void *aligned_zero(size_t bytes) {
    void *p = NULL;
    CHECK(posix_memalign(&p, ALIGN, bytes) == 0);
    memset(p, 0, bytes);
    return p;
}

struct worker_arg {
    struct proj_pipeline_ctx *pipe;
    int index;
};

struct worker_driver {
#ifdef FIXED_THREADS
    struct fixed_projector *pool;
#else
    pthread_t threads[WORKERS];
    struct worker_arg args[WORKERS];
#endif
};

#ifndef FIXED_THREADS
static void *indexed_worker_entry(void *arg) {
    struct worker_arg *worker = arg;
    return (void *)(uintptr_t)fixed_prefill_proj_pipeline_worker(worker->pipe, worker->index, WORKERS);
}
#endif

static void workers_start(struct pipeline_case *test, struct worker_driver *driver) {
#ifdef FIXED_THREADS
    driver->pool = NULL;
    CHECK(fixed_projector_create(&driver->pool) == 0);
    CHECK(fixed_pool_bg_begin(driver->pool, FIXED_BG_OP_PROJ_PIPE, &test->pipe) == 0);
#else
    for (int worker = 0; worker < WORKERS; ++worker) {
        driver->args[worker].pipe = &test->pipe;
        driver->args[worker].index = worker;
        CHECK(pthread_create(&driver->threads[worker], NULL, indexed_worker_entry,
                             &driver->args[worker]) == 0);
    }
#endif
}

static int workers_join(struct worker_driver *driver) {
#ifdef FIXED_THREADS
    const int status = fixed_pool_bg_join(driver->pool);
    CHECK(fixed_projector_destroy(driver->pool) == 0);
    return status;
#else
    int failed = 0;
    for (int worker = 0; worker < WORKERS; ++worker) {
        void *status = NULL;
        CHECK(pthread_join(driver->threads[worker], &status) == 0);
        failed |= (uintptr_t)status != 0;
    }
    return failed;
#endif
}

static void worker_yield(void) {
#ifndef FIXED_THREADS
    sched_yield();
#endif
}

static void run_concurrent_case(size_t rows, size_t outputs) {
#ifdef FIXED_THREADS
    printf("projection case rows=%zu outputs=%zu start\n", rows, outputs);
    fflush(stdout);
#endif
    const size_t count = rows * outputs;
    const struct fixed_encoding encoding = {1.0, 0};
    int32_t *blocks = aligned_zero(count * sizeof(*blocks));
    int32_t *row_sums = aligned_zero(outputs * sizeof(*row_sums));
    int32_t *soa_memory = aligned_zero(outputs * 5 * sizeof(*soa_memory));
    float *scales = aligned_zero(outputs * sizeof(*scales));
    uint16_t *stage = aligned_zero(count * sizeof(*stage));
    uint16_t *expected = aligned_zero(count * sizeof(*expected));
    uint16_t *actual = aligned_zero(count * sizeof(*actual));
    struct fixed_prefill_project_channel *channels = aligned_zero(outputs * sizeof(*channels));
    struct project_soa soa;
    for (size_t i = 0; i < count; ++i) blocks[i] = (int32_t)(i % 255) - 127;
    for (size_t col = 0; col < outputs; ++col) scales[col] = 1.0f;
    CHECK(fixed_prefill_project_prepare(row_sums, scales, outputs, encoding, encoding, channels) == 0);
    CHECK(project_soa_prepare(channels, outputs, soa_memory, outputs * 5, &soa) == 0);
    CHECK(fixed_prefill_project_blocks_prepared(blocks, rows, outputs, encoding, channels,
                                                stage, count, expected) == 0);

    const int trials = outputs >= 896 ? 4 : 1;
    for (int trial = 0; trial < trials; ++trial) {
        struct pipeline_case test;
        memset(&test, 0, sizeof(test));
        memset(actual, 0xa5, count * sizeof(*actual));
        test.blocks = blocks;
        test.outputs = outputs;
        test.pipe.channels = channels;
        test.pipe.soa = &soa;
        test.pipe.out = encoding;
        test.pipe.rows = rows;
        test.pipe.width = outputs;
        test.pipe.codes = actual;
        struct worker_driver driver;
        workers_start(&test, &driver);
        int chunks = 0;
        for (size_t begin = 0; begin < outputs; begin += CHUNK) {
            const size_t end = begin + CHUNK < outputs ? begin + CHUNK : outputs;
            CHECK(fixed_prefill_proj_pipeline_publish(&test.pipe, blocks, begin, end) == 0);
            ++chunks;
            worker_yield();
        }
        __atomic_store_n(&test.pipe.producer_done, 1, __ATOMIC_RELEASE);
        CHECK(workers_join(&driver) == 0);
        CHECK(test.pipe.ready_chunks == chunks);
        CHECK(!memcmp(actual, expected, count * sizeof(*actual)));
        size_t covered = 0;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            CHECK(test.pipe.col_begin[chunk] == covered);
            covered = test.pipe.col_end[chunk];
        }
        CHECK(covered == outputs);
    }

#ifdef FIXED_THREADS
    printf("projection case rows=%zu outputs=%zu done\n", rows, outputs);
    fflush(stdout);
#endif
    free(channels);
    free(actual);
    free(expected);
    free(stage);
    free(scales);
    free(soa_memory);
    free(row_sums);
    free(blocks);
}

static void test_publication_rejects_pointer_rewrite(void) {
    int32_t first[32] = {0}, second[32] = {0};
    struct proj_pipeline_ctx pipe;
    memset(&pipe, 0, sizeof(pipe));
    pipe.width = 896;
    CHECK(fixed_prefill_proj_pipeline_publish(&pipe, first, 0, 256) == 0);
    CHECK(pipe.ready_chunks == 1);
    CHECK(fixed_prefill_proj_pipeline_publish(&pipe, second, 256, 512) != 0);
    CHECK(pipe.ready_chunks == 1);
    CHECK(pipe.blocks == first);
}

static void test_publication_rejects_bad_ranges_and_capacity(void) {
    int32_t blocks[32] = {0};
    struct proj_pipeline_ctx pipe;
    memset(&pipe, 0, sizeof(pipe));
    pipe.width = 1056;
    CHECK(fixed_prefill_proj_pipeline_publish(NULL, blocks, 0, 32) != 0);
    CHECK(fixed_prefill_proj_pipeline_publish(&pipe, NULL, 0, 32) != 0);
    CHECK(fixed_prefill_proj_pipeline_publish(&pipe, blocks, 0, 0) != 0);
    CHECK(fixed_prefill_proj_pipeline_publish(&pipe, blocks, 0, 127) != 0);
    CHECK(fixed_prefill_proj_pipeline_publish(&pipe, blocks, 32, 64) != 0);
    CHECK(pipe.ready_chunks == 0);
    CHECK(fixed_prefill_proj_pipeline_publish(&pipe, blocks, 0, 256) == 0);
    CHECK(fixed_prefill_proj_pipeline_publish(&pipe, blocks, 512, 768) != 0);
    CHECK(pipe.ready_chunks == 1);
    memset(&pipe, 0, sizeof(pipe));
    pipe.width = (PROJ_PIPE_MAX_CHUNKS + 1) * 32;
    for (size_t begin = 0; begin < PROJ_PIPE_MAX_CHUNKS * 32; begin += 32)
        CHECK(fixed_prefill_proj_pipeline_publish(&pipe, blocks, begin, begin + 32) == 0);
    CHECK(pipe.ready_chunks == PROJ_PIPE_MAX_CHUNKS);
    CHECK(fixed_prefill_proj_pipeline_publish(&pipe, blocks, PROJ_PIPE_MAX_CHUNKS * 32,
                                             (PROJ_PIPE_MAX_CHUNKS + 1) * 32) != 0);
    CHECK(pipe.ready_chunks == PROJ_PIPE_MAX_CHUNKS);
}

static void test_incomplete_coverage_is_rejected(void) {
    enum { OUTPUTS = 128, ROWS = 64 };
    const struct fixed_encoding encoding = {1.0, 0};
    int32_t blocks[ROWS * OUTPUTS] = {0};
    int32_t row_sums[OUTPUTS] = {0};
    int32_t soa_memory[OUTPUTS * 5] __attribute__((aligned(128))) = {0};
    float scales[OUTPUTS];
    uint16_t codes[ROWS * OUTPUTS];
    struct fixed_prefill_project_channel channels[OUTPUTS];
    struct project_soa soa;
    for (size_t col = 0; col < OUTPUTS; ++col) scales[col] = 1.0f;
    CHECK(fixed_prefill_project_prepare(row_sums, scales, OUTPUTS, encoding, encoding, channels) == 0);
    CHECK(project_soa_prepare(channels, OUTPUTS, soa_memory, OUTPUTS * 5, &soa) == 0);
    struct proj_pipeline_ctx pipe;
    memset(&pipe, 0, sizeof(pipe));
    pipe.channels = channels;
    pipe.soa = &soa;
    pipe.out = encoding;
    pipe.rows = ROWS;
    pipe.width = OUTPUTS;
    pipe.codes = codes;
    CHECK(fixed_prefill_proj_pipeline_publish(&pipe, blocks, 0, 32) == 0);
    __atomic_store_n(&pipe.producer_done, 1, __ATOMIC_RELEASE);
    CHECK(fixed_prefill_proj_pipeline_worker(&pipe, 0, WORKERS) != 0);
}

static void test_pool_rejects_invalid_and_overlap(void) {
    struct fixed_projector *pool = NULL;
    CHECK(fixed_projector_create(&pool) == 0);
    struct proj_pipeline_ctx pipe;
    memset(&pipe, 0, sizeof(pipe));
    CHECK(fixed_pool_bg_begin(pool, 99, &pipe) != 0);
    CHECK(fixed_pool_bg_begin(pool, FIXED_BG_OP_PROJ_PIPE, &pipe) == 0);
    CHECK(fixed_pool_bg_begin(pool, FIXED_BG_OP_PROJ_PIPE, &pipe) != 0);
    const struct fixed_encoding encoding = {1.0, 0};
    uint16_t x[896] = {0}, y[896];
    double gamma[896] = {0}, bias[896] = {0};
    const struct fixed_prefill_rms_work work = {x, gamma, bias, encoding, encoding, 1e-5, y};
    CHECK(fixed_pool_prefill_rows(pool, 1, FIXED_PREFILL_ROWS_RMS, &work) != 0);
    CHECK(fixed_pool_swiglu(pool, NULL) != 0);
    CHECK(fixed_pool_attend(pool, NULL) != 0);
    CHECK(fixed_projector_destroy(pool) != 0);
    CHECK(fixed_pool_bg_join(pool) == 0);
    CHECK(fixed_pool_bg_begin(pool, FIXED_BG_OP_PROJ_PIPE, &pipe) == 0);
    CHECK(fixed_pool_bg_join(pool) == 0);
    CHECK(fixed_projector_destroy(pool) == 0);
}

static int run_stream_once(struct fixed_prefill_hmx *hmx, const uint16_t *input,
                           struct fixed_prefill_project_channel *channels,
                           const struct project_soa *soa, uint16_t *actual,
                           int fail_after, int *producer_status) {
    enum { ROWS = WORKERS, OUTPUTS = 896 };
    struct pipeline_case test;
    memset(&test, 0, sizeof(test));
    memset(actual, 0xa5, ROWS * OUTPUTS * sizeof(*actual));
    test.pipe.channels = channels;
    test.pipe.soa = soa;
    test.pipe.out = (struct fixed_encoding){1.0, 0};
    test.pipe.rows = ROWS;
    test.pipe.width = OUTPUTS;
    test.pipe.codes = actual;
    struct worker_driver driver;
    workers_start(&test, &driver);
    fixed_prefill_hmx_fake_stream_fault(fail_after, 32);
    *producer_status = fixed_prefill_hmx_project_blocks_stream(hmx, FIXED_PREFILL_Q, input, ROWS, &test.pipe);
    __atomic_store_n(&test.pipe.producer_done, 1, __ATOMIC_RELEASE);
    const int worker_failed = workers_join(&driver);
    return *producer_status || worker_failed ? -1 : 0;
}

static void test_stream_fault_matrix_and_retry(void) {
    // One row per consumer is sufficient for faults; full row batches are tested separately.
    enum { ROWS = WORKERS, OUTPUTS = 896 };
    const int widths[FIXED_PREFILL_OPS] = {896, 896, 896, 896, 896, 896, 4864};
    const int outputs[FIXED_PREFILL_OPS] = {896, 128, 128, 896, 4864, 4864, 896};
    int8_t *owned[FIXED_PREFILL_OPS];
    const int8_t *weights[FIXED_PREFILL_OPS];
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        const size_t bytes = (size_t)widths[op] * outputs[op];
        owned[op] = aligned_zero(bytes);
        weights[op] = owned[op];
    }
    for (int col = 0; col < OUTPUTS; ++col)
        for (int k = 0; k < widths[0]; ++k)
            owned[0][(size_t)col * widths[0] + k] = (int8_t)((col + k) % 3 - 1);
    struct fixed_prefill_hmx *hmx = NULL;
    CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &hmx) == 0);
    CHECK(fixed_prefill_hmx_lock(hmx) == 0);
    uint16_t *input = aligned_zero(ROWS * widths[0] * sizeof(*input));
    for (size_t i = 0; i < ROWS * (size_t)widths[0]; ++i) input[i] = (uint16_t)(i * 997u);
    const int32_t *raw = NULL;
    CHECK(fixed_prefill_hmx_project_blocks(hmx, FIXED_PREFILL_Q, input, ROWS, &raw) == 0);
    const struct fixed_encoding encoding = {1.0, 0};
    int32_t *row_sums = aligned_zero(OUTPUTS * sizeof(*row_sums));
    int32_t *soa_memory = aligned_zero(OUTPUTS * 5 * sizeof(*soa_memory));
    float *scales = aligned_zero(OUTPUTS * sizeof(*scales));
    uint16_t *stage = aligned_zero(ROWS * OUTPUTS * sizeof(*stage));
    uint16_t *expected = aligned_zero(ROWS * OUTPUTS * sizeof(*expected));
    uint16_t *actual = aligned_zero(ROWS * OUTPUTS * sizeof(*actual));
    struct fixed_prefill_project_channel *channels = aligned_zero(OUTPUTS * sizeof(*channels));
    memcpy(row_sums, fixed_prefill_hmx_row_sums(hmx, FIXED_PREFILL_Q), OUTPUTS * sizeof(*row_sums));
    for (size_t col = 0; col < OUTPUTS; ++col) scales[col] = 1.0f;
    CHECK(fixed_prefill_project_prepare(row_sums, scales, OUTPUTS, encoding, encoding, channels) == 0);
    struct project_soa soa;
    CHECK(project_soa_prepare(channels, OUTPUTS, soa_memory, OUTPUTS * 5, &soa) == 0);
    CHECK(fixed_prefill_project_blocks_prepared(raw, ROWS, OUTPUTS, encoding, channels,
                                                stage, ROWS * OUTPUTS, expected) == 0);
    enum { CHUNKS = (OUTPUTS + CHUNK - 1) / CHUNK };
    static const int failures[] = {0, 1, CHUNKS - 1, CHUNKS};
    for (size_t i = 0; i < sizeof failures / sizeof failures[0]; ++i) {
#ifdef FIXED_THREADS
        printf("projection producer fault=%d start\n", failures[i]);
        fflush(stdout);
#endif
        int producer_status = 0;
        CHECK(run_stream_once(hmx, input, channels, &soa, actual, failures[i], &producer_status) != 0);
        CHECK(producer_status != 0);
        CHECK(run_stream_once(hmx, input, channels, &soa, actual, -1, &producer_status) == 0);
        CHECK(producer_status == 0);
        CHECK(!memcmp(actual, expected, ROWS * OUTPUTS * sizeof(*actual)));
    }
    const double saved = channels[300].multiplier;
    const uint64_t saved_integer = channels[300].integer_multiplier;
    channels[300].multiplier = NAN;
    channels[300].integer_multiplier = 0;
    int producer_status = 0;
    CHECK(run_stream_once(hmx, input, channels, &soa, actual, -1, &producer_status) != 0);
    CHECK(producer_status == 0);
    channels[300].multiplier = saved;
    channels[300].integer_multiplier = saved_integer;
    CHECK(run_stream_once(hmx, input, channels, &soa, actual, -1, &producer_status) == 0);
    CHECK(!memcmp(actual, expected, ROWS * OUTPUTS * sizeof(*actual)));
    fixed_prefill_hmx_fake_stream_fault(-1, 0);
    fixed_prefill_hmx_unlock(hmx);
    fixed_prefill_hmx_destroy(hmx);
    for (int op = FIXED_PREFILL_OPS - 1; op >= 0; --op) free(owned[op]);
    free(channels); free(actual); free(expected); free(stage);
    free(scales); free(soa_memory); free(row_sums); free(input);
}

int main(void) {
    test_pool_rejects_invalid_and_overlap();
    test_stream_fault_matrix_and_retry();
    static const size_t outputs[] = {128, 896, 4864};
    static const size_t rows[] = {64, 256};
    for (size_t r = 0; r < sizeof rows / sizeof rows[0]; ++r)
        for (size_t o = 0; o < sizeof outputs / sizeof outputs[0]; ++o)
            run_concurrent_case(rows[r], outputs[o]);
    test_publication_rejects_pointer_rewrite();
    test_publication_rejects_bad_ranges_and_capacity();
    test_incomplete_coverage_is_rejected();
    puts("FIXED_PREFILL_PIPELINE_UNIT PASS");
    return 0;
}
