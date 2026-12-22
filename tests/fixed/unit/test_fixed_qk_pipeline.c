#include "fixed_prefill_hmx.h"
#include "fixed_project.h"
#include "fixed_prefill_softmax.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum { ALIGN = 128, ROWS = 64, KEYS = 512, HEADS = 14, GROUPS = 2, DIM = 64, HIDDEN = 896,
       SCORE = HEADS * ROWS * KEYS };
static const struct fixed_encoding qe = {0.001, -1000};
static const struct fixed_encoding ke = {0.01, -100};
static const struct fixed_encoding out = {0.001, -2000};

static void *aligned_zero(size_t bytes) {
    void *p = NULL;
    CHECK(posix_memalign(&p, ALIGN, bytes) == 0);
    memset(p, 0, bytes);
    return p;
}

static struct fixed_prefill_hmx *make_hmx(void) {
    static const int widths[FIXED_PREFILL_OPS] = {128, 128, 128, 128, 128, 128, 128};
    static const int outputs[FIXED_PREFILL_OPS] = {32, 32, 32, 32, 32, 32, 32};
    int8_t *owned[FIXED_PREFILL_OPS];
    const int8_t *weights[FIXED_PREFILL_OPS];
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        owned[op] = aligned_zero((size_t)widths[op] * outputs[op]);
        weights[op] = owned[op];
        for (int n = 0; n < outputs[op]; ++n)
            for (int k = 0; k < widths[op]; ++k)
                owned[op][(size_t)n * widths[op] + k] = (int8_t)((op + n + k) % 7 - 3);
    }
    struct fixed_prefill_hmx *hmx = NULL;
    CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &hmx) == 0);
    for (int op = FIXED_PREFILL_OPS - 1; op >= 0; --op) free(owned[op]);
    CHECK(fixed_prefill_hmx_lock(hmx) == 0);
    return hmx;
}

static void check_same(const uint16_t *actual, const uint16_t *expected, const char *label) {
    for (size_t i = 0; i < SCORE; ++i)
        if (actual[i] != expected[i]) {
            const size_t col = i % KEYS, row = i / KEYS % ROWS, head = i / (ROWS * KEYS);
            fprintf(stderr, "%s mismatch head=%zu row=%zu col=%zu actual=%u expected=%u\n",
                    label, head, row, col, actual[i], expected[i]);
            CHECK(0);
        }
}

static int pipeline(struct fixed_prefill_hmx *hmx, struct fixed_projector *pool,
                    const uint16_t *query, const uint8_t *key, const int32_t *key_sum,
                    const uint16_t *table, uint16_t *score,
                    int producer_head, int producer_tile, int worker_head, int after_all) {
    fixed_prefill_qk_fault_inject(producer_head, producer_tile, worker_head, after_all);
    return fixed_prefill_hmx_qk_score_pipelined(hmx, pool, query, ROWS, 0, key, key_sum,
                                                qe, ke, out, table, score);
}

static void test_av_faults(struct fixed_prefill_hmx *hmx) {
    const struct fixed_encoding pe = {1.0 / 65536.0, 0};
    const struct fixed_encoding ve = {0.01, -100};
    const size_t plane_bytes = ROWS * ROWS;
    uint16_t *dense = aligned_zero(SCORE * sizeof(*dense));
    uint8_t *bytes = aligned_zero(HEADS * 2 * plane_bytes);
    uint32_t *sums = aligned_zero(HEADS * ROWS * sizeof(*sums));
    uint8_t *value = aligned_zero(KEYS * GROUPS * DIM);
    uint16_t *expected = aligned_zero(ROWS * HIDDEN * sizeof(*expected));
    uint16_t *actual = aligned_zero(ROWS * HIDDEN * sizeof(*actual));
    struct fixed_av_panel panel = {bytes, sums, 0};
    for (size_t head = 0; head < HEADS; ++head)
        for (size_t row = 0; row < ROWS; ++row) {
            const size_t at = (head * ROWS + row) * KEYS;
            for (size_t col = 0; col <= row; ++col) dense[at + col] = 1;
            fixed_prefill_av_pack_row(dense + at, head, row, &panel);
        }
    for (size_t i = 0; i < KEYS * GROUPS * DIM; ++i) value[i] = (uint8_t)(i * 31 + 100);
    CHECK(fixed_prefill_hmx_av(hmx, dense, ROWS, 0, value, pe, ve, out, expected) == 0);
    CHECK(fixed_prefill_hmx_av_panel(hmx, &panel, value, pe, ve, out, actual) == 0);
    CHECK(!memcmp(actual, expected, ROWS * HIDDEN * sizeof(*actual)));
    static const int faults[][3] = {{0, 0, 0}, {1, 13, 1}};
    for (size_t i = 0; i < sizeof faults / sizeof faults[0]; ++i) {
        fixed_prefill_av_fault_inject(faults[i][0], faults[i][1], faults[i][2]);
        memset(actual, 0x5a, ROWS * HIDDEN * sizeof(*actual));
        CHECK(fixed_prefill_hmx_av_panel(hmx, &panel, value, pe, ve, out, actual) != 0);
        for (size_t j = 0; j < ROWS * (size_t)HIDDEN; ++j) CHECK(actual[j] == 0x5a5a);
        fixed_prefill_av_fault_inject(-1, -1, -1);
        CHECK(fixed_prefill_hmx_av_panel(hmx, &panel, value, pe, ve, out, actual) == 0);
        CHECK(!memcmp(actual, expected, ROWS * HIDDEN * sizeof(*actual)));
    }
    free(actual); free(expected); free(value); free(sums); free(bytes); free(dense);
}

int main(void) {
    struct fixed_prefill_hmx *hmx = make_hmx();
    struct fixed_projector *pool = NULL;
    CHECK(fixed_projector_create(&pool) == 0);
    uint16_t *query = aligned_zero(ROWS * HIDDEN * sizeof(*query));
    uint8_t *key = aligned_zero(KEYS * GROUPS * DIM);
    int32_t *key_sum = aligned_zero(KEYS * GROUPS * sizeof(*key_sum));
    uint16_t *table = aligned_zero(65536 * sizeof(*table));
    uint16_t *expected = aligned_zero(SCORE * sizeof(*expected));
    uint16_t *actual = aligned_zero(SCORE * sizeof(*actual));
    uint16_t *fallback = aligned_zero(SCORE * sizeof(*fallback));
    for (size_t i = 0; i < ROWS * (size_t)HIDDEN; ++i) query[i] = (uint16_t)(i * 977u + 1000);
    for (size_t col = 0; col < KEYS; ++col)
        for (size_t group = 0; group < GROUPS; ++group)
            for (size_t d = 0; d < DIM; ++d) {
                const size_t at = col * GROUPS * DIM + group * DIM + d;
                key[at] = (uint8_t)(col * 7 + group * 31 + d * 3);
                key_sum[col * GROUPS + group] += key[at];
            }
    for (size_t i = 0; i < 65536; ++i) table[i] = (uint16_t)i;
    CHECK(fixed_prefill_hmx_qk_score(hmx, query, ROWS, 0, key, key_sum, qe, ke, out, table, expected) == 0);
    CHECK(pipeline(hmx, pool, query, key, key_sum, table, actual, -1, -1, -1, 0) == 0);
    check_same(actual, expected, "pipeline");

    static const int faults[][4] = {
        {0, 0, -1, 0},
        {7, 0, -1, 0},
        {-1, -1, -1, 1},
        {-1, -1, 3, 0},
    };
    for (size_t i = 0; i < sizeof faults / sizeof faults[0]; ++i) {
        memset(actual, 0xa5, SCORE * sizeof(*actual));
        CHECK(pipeline(hmx, pool, query, key, key_sum, table, actual,
                       faults[i][0], faults[i][1], faults[i][2], faults[i][3]) != 0);
        memset(actual, 0, SCORE * sizeof(*actual));
        CHECK(pipeline(hmx, pool, query, key, key_sum, table, actual, -1, -1, -1, 0) == 0);
        check_same(actual, expected, "pipeline");
    }

    const int32_t saved = key_sum[0];
    key_sum[0] = -1;
    CHECK(fixed_prefill_hmx_qk_score(hmx, query, ROWS, 0, key, key_sum, qe, ke, out, table, fallback) == 0);
    memset(actual, 0, SCORE * sizeof(*actual));
    CHECK(pipeline(hmx, pool, query, key, key_sum, table, actual, -1, -1, -1, 0) == 0);
    check_same(actual, fallback, "key-sum fallback");
    key_sum[0] = saved;
    memset(actual, 0, SCORE * sizeof(*actual));
    CHECK(pipeline(hmx, pool, query, key, key_sum, table, actual, -1, -1, -1, 0) == 0);
    check_same(actual, expected, "pipeline");

    test_av_faults(hmx);
    fixed_prefill_qk_fault_inject(-1, -1, -1, 0);
    CHECK(fixed_projector_destroy(pool) == 0);
    fixed_prefill_hmx_unlock(hmx);
    fixed_prefill_hmx_destroy(hmx);
    free(fallback); free(actual); free(expected); free(table); free(key_sum); free(key); free(query);
    puts("FIXED_QK_PIPELINE_FAULT_UNIT PASS");
    return 0;
}
