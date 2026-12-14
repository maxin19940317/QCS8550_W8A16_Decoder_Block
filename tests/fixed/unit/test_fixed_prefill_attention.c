#include "fixed_prefill_hmx.h"
#include "fixed_prefill_softmax.h"
#include "fixed_project.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum { ALIGN = 128, ROWS = 64, ALL_ROWS = 512, HEADS = 14, GROUPS = 2, DIM = 64, HIDDEN = 896 };
enum { SCORE_CODES = HEADS * ROWS * ALL_ROWS, ATTENTION_CODES = ROWS * HIDDEN };

struct meta_encoding { double scale; int32_t offset; uint32_t reserved; };
struct meta { char magic[4]; uint32_t version, count, reserved; struct meta_encoding e[7]; };

static void *aligned_zero(size_t bytes) {
    void *p = NULL;
    CHECK(posix_memalign(&p, ALIGN, bytes) == 0);
    memset(p, 0, bytes);
    return p;
}

static void read_exact(const char *directory, const char *name, void *data, size_t bytes) {
    char path[1024];
    CHECK(snprintf(path, sizeof path, "%s/%s", directory, name) > 0);
    FILE *file = fopen(path, "rb");
    CHECK(file != NULL);
    CHECK(fread(data, 1, bytes, file) == bytes && fgetc(file) == EOF && fclose(file) == 0);
}

static struct fixed_encoding encoding(const struct meta *m, int index) {
    const struct fixed_encoding e = {m->e[index].scale, m->e[index].offset};
    return e;
}

static uint16_t reference_product(int64_t product, int64_t weight_sum, int32_t input_offset,
                                  double multiplier, struct fixed_encoding out) {
    const int64_t acc = ((product >> 8) + ((weight_sum * input_offset + 127) >> 8)) * 256;
    const double value = (double)acc * multiplier;
    const double code = floor(floor(value * 256 + 0.5) / 256 + 0.5) - out.offset;
    return (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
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

static void test_fixture(const char *directory) {
    struct meta meta;
    read_exact(directory, "meta.bin", &meta, sizeof meta);
    CHECK(!memcmp(meta.magic, "G3FX", 4) && meta.version == 1 && meta.count == 7 && !meta.reserved);
    for (int i = 0; i < 7; ++i) CHECK(meta.e[i].reserved == 0 && isfinite(meta.e[i].scale) && meta.e[i].scale > 0);
    uint16_t *query = aligned_zero((size_t)ALL_ROWS * HIDDEN * 2);
    uint8_t *key = aligned_zero((size_t)ALL_ROWS * GROUPS * DIM);
    int32_t *key_sum = aligned_zero((size_t)ALL_ROWS * GROUPS * 4);
    uint16_t *qk = aligned_zero((size_t)HEADS * ALL_ROWS * ALL_ROWS * 2);
    uint16_t *score_fixture = aligned_zero((size_t)HEADS * ALL_ROWS * ALL_ROWS * 2);
    uint16_t *probability_fixture = aligned_zero((size_t)HEADS * ALL_ROWS * ALL_ROWS * 2);
    uint8_t *value = aligned_zero((size_t)ALL_ROWS * GROUPS * DIM);
    uint16_t *av = aligned_zero((size_t)ALL_ROWS * HIDDEN * 2);
    read_exact(directory, "query.u16", query, (size_t)ALL_ROWS * HIDDEN * 2);
    read_exact(directory, "key.u8", key, (size_t)ALL_ROWS * GROUPS * DIM);
    read_exact(directory, "key_sum.i32", key_sum, (size_t)ALL_ROWS * GROUPS * 4);
    read_exact(directory, "qk.u16", qk, (size_t)HEADS * ALL_ROWS * ALL_ROWS * 2);
    read_exact(directory, "score.u16", score_fixture, (size_t)HEADS * ALL_ROWS * ALL_ROWS * 2);
    read_exact(directory, "probability.u16", probability_fixture, (size_t)HEADS * ALL_ROWS * ALL_ROWS * 2);
    read_exact(directory, "value.u8", value, (size_t)ALL_ROWS * GROUPS * DIM);
    read_exact(directory, "av.u16", av, (size_t)ALL_ROWS * HIDDEN * 2);

    struct fixed_prefill_hmx *hmx = make_hmx();
    struct fixed_projector *projector = NULL;
    CHECK(fixed_projector_create(&projector) == 0);
    uint16_t *actual_score = aligned_zero((size_t)SCORE_CODES * 2);
    uint16_t *tile_score = aligned_zero((size_t)SCORE_CODES * 2);
    uint16_t *probability = aligned_zero((size_t)SCORE_CODES * 2);
    uint16_t *probability_again = aligned_zero((size_t)SCORE_CODES * 2);
    uint16_t *attention = aligned_zero((size_t)ATTENTION_CODES * 2);
    const size_t firsts[] = {0, 64, 448};
    size_t qk_checked = 0, p_checked = 0, av_checked = 0;
    for (size_t c = 0; c < sizeof firsts / sizeof firsts[0]; ++c) {
        const size_t first = firsts[c];
        memset(actual_score, 0x5a, (size_t)SCORE_CODES * 2);
        CHECK(fixed_prefill_hmx_qk(hmx, query + first * HIDDEN, ROWS, first, key, key_sum,
                                   encoding(&meta, 0), encoding(&meta, 1), encoding(&meta, 2), actual_score) == 0);
        for (size_t head = 0; head < HEADS; ++head)
            for (size_t row = 0; row < ROWS; ++row) {
                const size_t visible = first + row + 1;
                const uint16_t *want = qk + (head * ALL_ROWS + first + row) * ALL_ROWS;
                const uint16_t *got = actual_score + (head * ROWS + row) * ALL_ROWS;
                CHECK(!memcmp(got, want, visible * 2));
                for (size_t col = visible; col < ALL_ROWS; ++col) CHECK(got[col] == 0x5a5a);
                qk_checked += visible;
                memcpy(tile_score + (head * ROWS + row) * ALL_ROWS,
                       score_fixture + (head * ALL_ROWS + first + row) * ALL_ROWS, ALL_ROWS * 2);
            }
        memset(probability, 0x5a, (size_t)SCORE_CODES * 2);
        CHECK(fixed_pool_prefill_softmax_tile(projector, tile_score, ROWS, first, NULL, 0, 1, probability) != 0);
        for (size_t i = 0; i < (size_t)SCORE_CODES; ++i) CHECK(probability[i] == 0x5a5a);
        uint16_t *table = aligned_zero(65536 * 2);
        const size_t entries = fixed_prefill_exp_table(encoding(&meta, 3).scale, table, 65536);
        CHECK(entries != 0);
        CHECK(fixed_pool_prefill_softmax_tile(projector, tile_score, ROWS, first, table, entries, 1, probability) == 0);
        for (size_t head = 0; head < HEADS; ++head)
            for (size_t row = 0; row < ROWS; ++row) {
                const uint16_t *want = probability_fixture + (head * ALL_ROWS + first + row) * ALL_ROWS;
                const uint16_t *got = probability + (head * ROWS + row) * ALL_ROWS;
                CHECK(!memcmp(got, want, ALL_ROWS * 2));
                for (size_t col = first + row + 1; col < ALL_ROWS; ++col) CHECK(got[col] == 0);
                p_checked += ALL_ROWS;
            }
        if (first < 448) {
            for (size_t head = 0; head < HEADS; ++head)
                for (size_t row = 0; row < ROWS; ++row)
                    for (size_t col = first + row + 1; col < ALL_ROWS; ++col)
                        tile_score[(head * ROWS + row) * ALL_ROWS + col] ^= 0xffffu;
            memset(probability_again, 0x5a, (size_t)SCORE_CODES * 2);
            CHECK(fixed_pool_prefill_softmax_tile(projector, tile_score, ROWS, first, table, entries,
                                                  1, probability_again) == 0);
            CHECK(!memcmp(probability_again, probability, (size_t)SCORE_CODES * 2));
        }
        free(table);
        memset(attention, 0x5a, (size_t)ATTENTION_CODES * 2);
        CHECK(fixed_prefill_hmx_av(hmx, probability, ROWS, first, value,
                                   encoding(&meta, 4), encoding(&meta, 5), encoding(&meta, 6), attention) == 0);
        CHECK(!memcmp(attention, av + first * HIDDEN, (size_t)ATTENTION_CODES * 2));
        av_checked += ATTENTION_CODES;
    }

    memset(actual_score, 0x5a, (size_t)SCORE_CODES * 2);
    CHECK(fixed_prefill_hmx_qk(hmx, query, 63, 0, key, key_sum, encoding(&meta, 0),
                               encoding(&meta, 1), encoding(&meta, 2), actual_score) != 0);
    CHECK(fixed_prefill_hmx_qk(hmx, query, ROWS, 1, key, key_sum, encoding(&meta, 0),
                               encoding(&meta, 1), encoding(&meta, 2), actual_score) != 0);
    struct fixed_encoding invalid = encoding(&meta, 0);
    invalid.scale = NAN;
    CHECK(fixed_prefill_hmx_qk(hmx, query, ROWS, 0, key, key_sum, invalid,
                               encoding(&meta, 1), encoding(&meta, 2), actual_score) != 0);
    for (size_t i = 0; i < (size_t)SCORE_CODES; ++i) CHECK(actual_score[i] == 0x5a5a);
    memset(attention, 0x5a, (size_t)ATTENTION_CODES * 2);
    CHECK(fixed_prefill_hmx_av(hmx, probability, ROWS, 449, value, encoding(&meta, 4),
                               encoding(&meta, 5), encoding(&meta, 6), attention) != 0);
    invalid = encoding(&meta, 5);
    invalid.scale = 0;
    CHECK(fixed_prefill_hmx_av(hmx, probability, ROWS, 0, value, encoding(&meta, 4),
                               invalid, encoding(&meta, 6), attention) != 0);
    for (size_t i = 0; i < (size_t)ATTENTION_CODES; ++i) CHECK(attention[i] == 0x5a5a);

    memset(probability, 0, (size_t)SCORE_CODES * 2);
    probability[(0 * ROWS + 63) * ALL_ROWS + 0] = 32768;
    probability[(0 * ROWS + 63) * ALL_ROWS + 1] = 32768;
    probability[(1 * ROWS + 63) * ALL_ROWS + 0] = 32767;
    probability[(1 * ROWS + 63) * ALL_ROWS + 1] = 32768;
    probability[(2 * ROWS + 63) * ALL_ROWS + 0] = 123;
    CHECK(fixed_prefill_hmx_av(hmx, probability, ROWS, 0, value,
                               encoding(&meta, 4), encoding(&meta, 5), encoding(&meta, 6), attention) == 0);
    for (int head = 0; head < 3; ++head)
        for (int d = 0; d < DIM; ++d) {
            const size_t visible = 64, row = 63, group = head / 7;
            int64_t product = 0, column = 0, total = 0;
            for (size_t p = 0; p < visible; ++p) {
                const uint16_t code = probability[(head * ROWS + row) * ALL_ROWS + p];
                const uint8_t v = value[p * GROUPS * DIM + group * DIM + d];
                product += (int64_t)code * v;
                column += v;
                total += code;
            }
            const uint16_t want = reference_product(product + encoding(&meta, 5).offset * total,
                column + (int64_t)visible * encoding(&meta, 5).offset, encoding(&meta, 4).offset,
                encoding(&meta, 5).scale * encoding(&meta, 4).scale / encoding(&meta, 6).scale,
                encoding(&meta, 6));
            CHECK(attention[row * HIDDEN + head * DIM + d] == want);
        }

    printf("FIXED_PREFILL_ATTENTION qk_codes=%zu p16_codes=%zu av_codes=%zu failed=0\n",
           qk_checked, p_checked, av_checked);
    fixed_projector_destroy(projector);
    fixed_prefill_hmx_unlock(hmx);
    fixed_prefill_hmx_destroy(hmx);
    free(attention); free(probability_again); free(probability); free(tile_score); free(actual_score);
    free(av); free(value); free(probability_fixture); free(score_fixture); free(qk); free(key_sum); free(key); free(query);
}

int main(int argc, char **argv) {
    CHECK(argc == 2);
    test_fixture(argv[1]);
    return 0;
}
