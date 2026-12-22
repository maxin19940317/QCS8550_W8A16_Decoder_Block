#include "fixed_prefill_hmx.h"
#include "fixed_prefill_softmax.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum { ALIGN = 128, HEADS = 14, ROWS = 64, ALL_ROWS = 512, DIM = 64,
       GROUPS = 2, HIDDEN = 896, MAX_PANEL_BYTES = HEADS * 2 * ALL_ROWS * ROWS };

static uint16_t scores[ALL_ROWS] __attribute__((aligned(128)));
static uint16_t probability[ALL_ROWS] __attribute__((aligned(128)));
static uint16_t scratch[ALL_ROWS] __attribute__((aligned(128)));
static uint8_t reference_bytes[MAX_PANEL_BYTES] __attribute__((aligned(128)));
static uint8_t actual_bytes[MAX_PANEL_BYTES] __attribute__((aligned(128)));
static uint32_t reference_sums[HEADS * ROWS], actual_sums[HEADS * ROWS];
static uint16_t table[65536] __attribute__((aligned(128)));
static uint8_t value[ALL_ROWS * GROUPS * DIM] __attribute__((aligned(128)));
static uint16_t reference_av[ROWS * HIDDEN], actual_av[ROWS * HIDDEN];
static size_t cases;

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
    }
    struct fixed_prefill_hmx *hmx = NULL;
    CHECK(fixed_prefill_hmx_create(weights, widths, outputs, FIXED_PREFILL_OPS, &hmx) == 0);
    for (int op = FIXED_PREFILL_OPS - 1; op >= 0; --op) free(owned[op]);
    CHECK(fixed_prefill_hmx_lock(hmx) == 0);
    return hmx;
}

static void check_av_zero_point(struct fixed_prefill_hmx *hmx,
                                const struct fixed_av_panel *reference,
                                const struct fixed_av_panel *actual) {
    const struct fixed_encoding pe = {1.0 / 65536.0, 0};
    const struct fixed_encoding ve = {0.0436175, -134};
    const struct fixed_encoding out = {0.000116358, -34090};
    memset(value, 134, sizeof(value));
    CHECK(fixed_prefill_hmx_av_panel(hmx, reference, value, pe, ve, out, reference_av) == 0);
    CHECK(fixed_prefill_hmx_av_panel(hmx, actual, value, pe, ve, out, actual_av) == 0);
    for (size_t d = 0; d < DIM; ++d) {
        const size_t at = 63 * HIDDEN + d;
        if (reference_av[at] != actual_av[at]) {
            fprintf(stderr, "AV zero-point mismatch d=%zu reference=%u actual=%u ref_sum=%llu actual_sum=%llu\n",
                    d, reference_av[at], actual_av[at],
                    (unsigned long long)reference->sums[63], (unsigned long long)actual->sums[63]);
            CHECK(0);
        }
        CHECK(reference_av[at] == 34090);
    }
}

static void run_case(size_t first, size_t head, size_t row, int pattern, size_t one_hot,
                     size_t entries, struct fixed_prefill_hmx *hmx, int check_av) {
    const size_t visible = first + row + 1;
    const size_t width = first + ROWS;
    const size_t plane_bytes = width * ROWS;
    const size_t panel_bytes = HEADS * 2 * plane_bytes;
    CHECK(one_hot < visible);
    for (size_t col = 0; col < visible; ++col) {
        switch (pattern) {
        case 0: scores[col] = 0; break;
        case 1: scores[col] = UINT16_MAX; break;
        case 2: scores[col] = col == one_hot ? UINT16_MAX : 0; break;
        default: scores[col] = (uint16_t)((col * 977u + head * 313u + row * 67u + first) & 32767u); break;
        }
    }
    memset(reference_bytes, 0xa5, panel_bytes);
    memset(actual_bytes, 0xa5, panel_bytes);
    memset(reference_sums, 0xa5, sizeof(reference_sums));
    memset(actual_sums, 0xa5, sizeof(actual_sums));
    struct fixed_av_panel reference = {reference_bytes, reference_sums, first};
    struct fixed_av_panel actual = {actual_bytes, actual_sums, first};
    CHECK(fixed_prefill_softmax(scores, visible, table, entries, 1, probability) == 0);
    fixed_prefill_av_pack_row(probability, head, row, &reference);
    CHECK(fixed_prefill_softmax_av_pack(scores, visible, table, entries, 1, head, row,
                                        &actual, scratch) == 0);
    const size_t sum_index = head * ROWS + row;
    if (reference.sums[sum_index] != actual.sums[sum_index]) {
        fprintf(stderr, "panel sum mismatch first=%zu head=%zu row=%zu visible=%zu pattern=%d top=%zu reference=%llu actual=%llu\n",
                first, head, row, visible, pattern, one_hot,
                (unsigned long long)reference.sums[sum_index],
                (unsigned long long)actual.sums[sum_index]);
        CHECK(0);
    }
    const size_t head_bytes = 2 * plane_bytes;
    const size_t head_offset = head * head_bytes;
    CHECK(!memcmp(reference_bytes + head_offset, actual_bytes + head_offset, head_bytes));
    CHECK(!memcmp(reference_sums, actual_sums, sizeof(reference_sums)));
    uint32_t unpacked_sum = 0;
    const uint8_t *low = actual_bytes + head_offset;
    const uint8_t *high = low + plane_bytes;
    for (size_t col = 0; col < width; ++col) {
        const size_t at = fixed_av_panel_row_offset(row, col) + col % FIXED_AV_PANEL_COLS;
        unpacked_sum += low[at] + 256u * high[at];
    }
    CHECK(actual.sums[sum_index] == unpacked_sum);
    if (check_av) check_av_zero_point(hmx, &reference, &actual);
    ++cases;
}

static void test_all_panel_rows(size_t entries, struct fixed_prefill_hmx *hmx, size_t first) {
    CHECK(first < ALL_ROWS && first % ROWS == 0);
    for (size_t head = 0; head < HEADS; ++head)
        for (size_t row = 0; row < ROWS; ++row) {
            const size_t visible = first + row + 1;
            const int pattern = (int)((head + row + first / ROWS) & 3);
            const size_t top = (head * 31 + row * 17 + first) % visible;
            run_case(first, head, row, pattern, top, entries, hmx, 0);
        }
}

static void test_full_vector_and_tail_peaks(size_t entries, struct fixed_prefill_hmx *hmx) {
    static const size_t visible[] = {1, 63, 64, 65, 127, 128, 511, 512};
    static const size_t lanes[] = {0, 31, 32, 63};
    for (size_t v = 0; v < sizeof visible / sizeof visible[0]; ++v) {
        const size_t n = visible[v];
        const size_t first = n == 1 || n == 63 || n == 64 ? 0 :
                             n == 65 || n == 127 || n == 128 ? 64 : 448;
        const size_t row = n - first - 1;
        for (size_t lane = 0; lane < sizeof lanes / sizeof lanes[0]; ++lane)
            if (lanes[lane] < n)
                run_case(first, 0, row, 2, lanes[lane], entries, hmx,
                         n == 64 && lanes[lane] == 0);
        run_case(first, 0, row, 2, n - 1, entries, hmx, 0);
    }
}

int main(int argc, char **argv) {
    const size_t entries = fixed_prefill_exp_table(0.002315133111551404, table, 65536);
    CHECK(entries == 4492);
    struct fixed_prefill_hmx *hmx = make_hmx();
    if (argc == 1) {
        test_full_vector_and_tail_peaks(entries, hmx);
        for (size_t first = 0; first < ALL_ROWS; first += ROWS)
            test_all_panel_rows(entries, hmx, first);
    } else {
        CHECK(argc == 2);
        char *end = NULL;
        const unsigned long tile = strtoul(argv[1], &end, 10);
        CHECK(end && *end == 0 && tile < ALL_ROWS / ROWS);
        const size_t first = (size_t)tile * ROWS;
        if (!tile) test_full_vector_and_tail_peaks(entries, hmx);
        test_all_panel_rows(entries, hmx, first);
    }
    fixed_prefill_hmx_unlock(hmx);
    fixed_prefill_hmx_destroy(hmx);
    printf("FIXED_PREFILL_SOFTMAX_OPT_UNIT PASS cases=%zu\n", cases);
    return 0;
}
