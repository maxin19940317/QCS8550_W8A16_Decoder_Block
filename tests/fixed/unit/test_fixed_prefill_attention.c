#include "fixed_prefill_hmx.h"
#include "fixed_prefill_softmax.h"
#include "fixed_project.h"
#ifdef DECODER_BLOCK_FIXED_T512_QK_INTEGER
#include "fixed_prefill_kernels.h"
#endif

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum { ALIGN = 128, ROWS = 64, ALL_ROWS = 512, HEADS = 14, GROUPS = 2, DIM = 64, HIDDEN = 896 };
enum { SCORE_CODES = HEADS * ROWS * ALL_ROWS, ATTENTION_CODES = ROWS * HIDDEN };
enum fixture_encoding {
    E_QUERY, E_KEY, E_QK, E_ATTENTION_SCALE, E_SCALED_QK, E_SCALED_QK_NFC,
    E_MASK, E_MASK_NFC, E_MASKED_QK, E_SCORE, E_PROBABILITY, E_VALUE, E_AV,
    FIXTURE_ENCODINGS
};

struct meta_encoding { double scale; int32_t offset; uint32_t reserved; };
struct meta {
    char magic[4];
    uint32_t version, count, reserved;
    struct meta_encoding e[FIXTURE_ENCODINGS];
    uint16_t attention_scale_code, tail_reserved;
    uint32_t tail_reserved2;
};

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
    CHECK(!memcmp(meta.magic, "G3FX", 4) && meta.version == 2 &&
          meta.count == FIXTURE_ENCODINGS && !meta.reserved && !meta.tail_reserved && !meta.tail_reserved2);
    for (int i = 0; i < FIXTURE_ENCODINGS; ++i)
        CHECK(meta.e[i].reserved == 0 && isfinite(meta.e[i].scale) && meta.e[i].scale > 0);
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
#ifdef DECODER_BLOCK_FIXED_T512_QK_INTEGER
    {
        const struct fixed_encoding qe = encoding(&meta, E_QUERY);
        const struct fixed_encoding ke = encoding(&meta, E_KEY);
        const struct fixed_encoding out = encoding(&meta, E_QK);
        const double multiplier = qe.scale * ke.scale / out.scale;
        CHECK(multiplier > 0.0 && multiplier <= 1.0);
        const uint64_t fixed = (uint64_t)floor(multiplier * 0x1p40);
        size_t fast = 0, fallback = 0;
        for (int64_t blocks = -(INT64_C(1) << 22); blocks <= (INT64_C(1) << 22); ++blocks) {
            uint16_t code = 0;
            if (fixed_prefill_integer_requant(blocks, fixed, out.offset, &code)) {
                CHECK(code == reference_product(blocks * 256, 0, 0, multiplier, out));
                ++fast;
            } else {
                ++fallback;
            }
        }
        CHECK(fast && fallback);
    }
#ifdef FIXED_PREFILL_QK_STATS
    fixed_prefill_qk_stats_reset();
#endif
#endif
    struct fixed_projector *projector = NULL;
    CHECK(fixed_projector_create(&projector) == 0);
    uint16_t *actual_qk = aligned_zero((size_t)SCORE_CODES * 2);
    uint16_t *actual_score = aligned_zero((size_t)SCORE_CODES * 2);
    uint16_t *linked_qk = aligned_zero((size_t)SCORE_CODES * 2);
    uint16_t *linked_score = aligned_zero((size_t)SCORE_CODES * 2);
    uint16_t *probability = aligned_zero((size_t)SCORE_CODES * 2);
    uint16_t *probability_again = aligned_zero((size_t)SCORE_CODES * 2);
    uint16_t *attention = aligned_zero((size_t)ATTENTION_CODES * 2);
    const size_t firsts[] = {0, 64, 128, 192, 256, 320, 384, 448};
    const struct fixed_prefill_qk_postprocess_contract post = {
        encoding(&meta, E_QK), encoding(&meta, E_ATTENTION_SCALE),
        encoding(&meta, E_SCALED_QK), encoding(&meta, E_SCALED_QK_NFC),
        encoding(&meta, E_MASK), encoding(&meta, E_MASK_NFC),
        encoding(&meta, E_MASKED_QK), encoding(&meta, E_SCORE),
        meta.attention_scale_code
    };
#ifdef DECODER_BLOCK_FIXED_T512_SCORE_LUT
    uint16_t *score_table = aligned_zero(65536 * sizeof(*score_table));
    CHECK(fixed_prefill_qk_score_table(&post, score_table, 65536) == 0);
    CHECK(fixed_prefill_qk_score_table(&post, score_table, 65535) != 0);
    size_t code_index = 0;
    for (size_t head = 0; head < HEADS; ++head)
        for (size_t row = 0; row < ROWS; ++row)
            for (size_t col = 0; col < 448 + row + 1; ++col)
                actual_qk[(head * ROWS + row) * ALL_ROWS + col] = (uint16_t)code_index++;
    CHECK(code_index >= 65536);
    memset(actual_score, 0x5a, (size_t)SCORE_CODES * 2);
    CHECK(fixed_prefill_qk_postprocess(actual_qk, ROWS, 448, &post, actual_score) == 0);
    for (size_t head = 0; head < HEADS; ++head)
        for (size_t row = 0; row < ROWS; ++row)
            for (size_t col = 0; col < 448 + row + 1; ++col) {
                const size_t at = (head * ROWS + row) * ALL_ROWS + col;
                CHECK(actual_score[at] == score_table[actual_qk[at]]);
            }
#endif
    size_t qk_checked = 0, qk_score_different = 0, score_checked = 0, p_checked = 0, av_checked = 0;
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    CHECK(fixed_prefill_hmx_attention_begin(hmx) == 0);
    CHECK(fixed_prefill_hmx_attention_begin(hmx) != 0);
    memset(actual_qk, 0x5a, (size_t)SCORE_CODES * 2);
    CHECK(fixed_prefill_hmx_qk(hmx, query + ROWS * HIDDEN, ROWS, ROWS, key, key_sum,
                               encoding(&meta, E_QUERY), encoding(&meta, E_KEY),
                               encoding(&meta, E_QK), actual_qk) != 0);
    for (size_t i = 0; i < (size_t)SCORE_CODES; ++i) CHECK(actual_qk[i] == 0x5a5a);
    memset(attention, 0x5a, (size_t)ATTENTION_CODES * 2);
    CHECK(fixed_prefill_hmx_av(hmx, probability, ROWS, 0, value,
                               encoding(&meta, E_PROBABILITY), encoding(&meta, E_VALUE),
                               encoding(&meta, E_AV), attention) != 0);
    for (size_t i = 0; i < (size_t)ATTENTION_CODES; ++i) CHECK(attention[i] == 0x5a5a);
#endif
    for (size_t c = 0; c < sizeof firsts / sizeof firsts[0]; ++c) {
        const size_t first = firsts[c];
        memset(actual_qk, 0x5a, (size_t)SCORE_CODES * 2);
        CHECK(fixed_prefill_hmx_qk(hmx, query + first * HIDDEN, ROWS, first, key, key_sum,
                                   encoding(&meta, E_QUERY), encoding(&meta, E_KEY),
                                   encoding(&meta, E_QK), actual_qk) == 0);
        for (size_t head = 0; head < HEADS; ++head)
            for (size_t row = 0; row < ROWS; ++row) {
                const size_t visible = first + row + 1;
                const uint16_t *want = qk + (head * ALL_ROWS + first + row) * ALL_ROWS;
                const uint16_t *score_want = score_fixture + (head * ALL_ROWS + first + row) * ALL_ROWS;
                const uint16_t *got = actual_qk + (head * ROWS + row) * ALL_ROWS;
                CHECK(!memcmp(got, want, visible * 2));
                for (size_t col = 0; col < visible; ++col) qk_score_different += got[col] != score_want[col];
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == 7
                for (size_t col = visible; col < ALL_ROWS; ++col) CHECK(got[col] == 0);
#else
                for (size_t col = visible; col < ALL_ROWS; ++col) CHECK(got[col] == 0x5a5a);
#endif
                qk_checked += visible;
            }
        memset(actual_score, 0x5a, (size_t)SCORE_CODES * 2);
#ifdef FIXED_PREFILL_ATTENTION_BYPASS_MUTATION
        for (size_t head = 0; head < HEADS; ++head)
            for (size_t row = 0; row < ROWS; ++row) {
                const size_t visible = first + row + 1;
                memcpy(actual_score + (head * ROWS + row) * ALL_ROWS,
                       score_fixture + (head * ALL_ROWS + first + row) * ALL_ROWS,
                       visible * sizeof(*actual_score));
            }
#else
#ifdef DECODER_BLOCK_FIXED_T512_SCORE_LUT
        CHECK(fixed_prefill_qk_score_lookup(actual_qk, ROWS, first, score_table, actual_score) == 0);
#else
        CHECK(fixed_prefill_qk_postprocess(actual_qk, ROWS, first, &post, actual_score) == 0);
#endif
#endif
        for (size_t head = 0; head < HEADS; ++head)
            for (size_t row = 0; row < ROWS; ++row) {
                const size_t visible = first + row + 1;
                const uint16_t *want = score_fixture + (head * ALL_ROWS + first + row) * ALL_ROWS;
                const uint16_t *got = actual_score + (head * ROWS + row) * ALL_ROWS;
                CHECK(!memcmp(got, want, visible * 2));
                for (size_t col = visible; col < ALL_ROWS; ++col) CHECK(got[col] == 0x5a5a);
                score_checked += visible;
            }
        memcpy(linked_qk, actual_qk, (size_t)SCORE_CODES * sizeof(*linked_qk));
        for (size_t head = 0; head < HEADS; ++head)
            for (size_t row = 0; row < ROWS; ++row) {
                const size_t visible = first + row + 1;
                uint16_t *linked = linked_qk + (head * ROWS + row) * ALL_ROWS;
                for (size_t col = 0; col < visible; ++col) linked[col] ^= UINT16_MAX;
            }
        memset(linked_score, 0x5a, (size_t)SCORE_CODES * 2);
#ifdef FIXED_PREFILL_ATTENTION_BYPASS_MUTATION
        for (size_t head = 0; head < HEADS; ++head)
            for (size_t row = 0; row < ROWS; ++row) {
                const size_t visible = first + row + 1;
                memcpy(linked_score + (head * ROWS + row) * ALL_ROWS,
                       score_fixture + (head * ALL_ROWS + first + row) * ALL_ROWS,
                       visible * sizeof(*linked_score));
            }
#else
#ifdef DECODER_BLOCK_FIXED_T512_SCORE_LUT
        CHECK(fixed_prefill_qk_score_lookup(linked_qk, ROWS, first, score_table, linked_score) == 0);
#else
        CHECK(fixed_prefill_qk_postprocess(linked_qk, ROWS, first, &post, linked_score) == 0);
#endif
#endif
        CHECK(memcmp(linked_score, actual_score, (size_t)SCORE_CODES * 2) != 0);
        memset(probability, 0x5a, (size_t)SCORE_CODES * 2);
        CHECK(fixed_pool_prefill_softmax_tile(projector, actual_score, ROWS, first, NULL, 0, 1, probability) != 0);
        for (size_t i = 0; i < (size_t)SCORE_CODES; ++i) CHECK(probability[i] == 0x5a5a);
        uint16_t *table = aligned_zero(65536 * 2);
        const size_t entries = fixed_prefill_exp_table(encoding(&meta, E_SCORE).scale, table, 65536);
        CHECK(entries != 0);
        CHECK(fixed_pool_prefill_softmax_tile(projector, actual_score, ROWS, first, table, entries, 1, probability) == 0);
        for (size_t head = 0; head < HEADS; ++head)
            for (size_t row = 0; row < ROWS; ++row) {
                const size_t visible = first + row + 1;
                const uint16_t *want = probability_fixture + (head * ALL_ROWS + first + row) * ALL_ROWS;
                const uint16_t *got = probability + (head * ROWS + row) * ALL_ROWS;
                CHECK(!memcmp(got, want, visible * 2));
                for (size_t col = visible; col < ALL_ROWS; ++col) CHECK(got[col] == 0);
                p_checked += visible;
            }
        if (first < 448) {
            for (size_t head = 0; head < HEADS; ++head)
                for (size_t row = 0; row < ROWS; ++row)
                    for (size_t col = first + row + 1; col < ALL_ROWS; ++col)
                        actual_score[(head * ROWS + row) * ALL_ROWS + col] ^= 0xffffu;
            memset(probability_again, 0x5a, (size_t)SCORE_CODES * 2);
            CHECK(fixed_pool_prefill_softmax_tile(projector, actual_score, ROWS, first, table, entries,
                                                  1, probability_again) == 0);
            CHECK(!memcmp(probability_again, probability, (size_t)SCORE_CODES * 2));
        }
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
        uint32_t row_sums[HEADS * ROWS];
        const struct fixed_av_panel panel = {(uint8_t *)probability_again, row_sums, first};
        memset(probability_again, 0x5a, (size_t)SCORE_CODES * 2);
        CHECK(fixed_pool_prefill_softmax_av_panel(projector, actual_score, NULL, 0, 1, &panel) != 0);
        CHECK(probability_again[0] == 0x5a5a);
        CHECK(fixed_pool_prefill_softmax_av_panel(projector, actual_score, table, entries, 1, &panel) == 0);
        for (size_t head = 0; head < HEADS; ++head) {
            const size_t width = first + ROWS, plane_bytes = width * ROWS;
            const uint8_t *lo = panel.bytes + 2 * head * plane_bytes, *hi = lo + plane_bytes;
            for (size_t row = 0; row < ROWS; ++row) {
                uint32_t sum = 0;
                for (size_t col = 0; col < width; ++col) {
                    const size_t at = fixed_av_panel_row_offset(row, col) + col % FIXED_AV_PANEL_COLS;
                    const uint16_t expected = probability[(head * ROWS + row) * ALL_ROWS + col];
                    CHECK((lo[at] + 256u * hi[at]) == expected);
                    sum += expected;
                }
                CHECK(row_sums[head * ROWS + row] == sum);
            }
        }
#endif
        free(table);
        memset(attention, 0x5a, (size_t)ATTENTION_CODES * 2);
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
        if (first == 0) {
            struct fixed_encoding bad = encoding(&meta, E_VALUE);
            bad.scale = 0;
            CHECK(fixed_prefill_hmx_av(hmx, probability, ROWS, first, value,
                                       encoding(&meta, E_PROBABILITY), bad,
                                       encoding(&meta, E_AV), attention) != 0);
            for (size_t i = 0; i < (size_t)ATTENTION_CODES; ++i) CHECK(attention[i] == 0x5a5a);
        }
#endif
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
        struct fixed_av_panel invalid_panel = panel;
        invalid_panel.first += 1;
        CHECK(fixed_prefill_hmx_av_panel(hmx, &invalid_panel, value, encoding(&meta, E_PROBABILITY),
                                         encoding(&meta, E_VALUE), encoding(&meta, E_AV), attention) != 0);
        for (size_t i = 0; i < ATTENTION_CODES; ++i) CHECK(attention[i] == 0x5a5a);
        CHECK(fixed_prefill_hmx_av_panel(hmx, &panel, value, encoding(&meta, E_PROBABILITY),
                                         encoding(&meta, E_VALUE), encoding(&meta, E_AV), attention) == 0);
#else
        CHECK(fixed_prefill_hmx_av(hmx, probability, ROWS, first, value,
                                   encoding(&meta, E_PROBABILITY), encoding(&meta, E_VALUE),
                                   encoding(&meta, E_AV), attention) == 0);
#endif
        CHECK(!memcmp(attention, av + first * HIDDEN, (size_t)ATTENTION_CODES * 2));
        av_checked += ATTENTION_CODES;
    }
    CHECK(qk_score_different != 0);
#ifdef FIXED_PREFILL_QK_STATS
    {
        uint64_t fast, fallback;
        fixed_prefill_qk_stats(&fast, &fallback);
        CHECK(fast + fallback == qk_checked && fast > 0);
        printf("FIXED_PREFILL_QK fast=%llu fallback=%llu\n",
               (unsigned long long)fast, (unsigned long long)fallback);
    }
#endif
#if defined(DECODER_BLOCK_FIXED_T512_QK_INTEGER) && !defined(DECODER_BLOCK_FIXED_T512_KV_PANELS)
    for (int mode = 0; mode < 2; ++mode) {
        const struct fixed_encoding qe = encoding(&meta, E_QUERY), out = encoding(&meta, E_QK);
        struct fixed_encoding ke = encoding(&meta, E_KEY);
        if (mode == 0) ke.offset = -256;
        else ke.scale = out.scale / qe.scale * 2.0;
#ifdef FIXED_PREFILL_QK_STATS
        fixed_prefill_qk_stats_reset();
#endif
        CHECK(fixed_prefill_hmx_qk(hmx, query, ROWS, 0, key, key_sum, qe, ke, out, actual_qk) == 0);
        for (size_t head = 0; head < HEADS; ++head)
            for (size_t row = 0; row < ROWS; ++row)
                for (size_t col = 0; col <= row; ++col) {
                    const size_t group = head / 7;
                    int64_t product = 0;
                    for (size_t d = 0; d < DIM; ++d)
                        product += (int64_t)query[row * HIDDEN + head * DIM + d] *
                                   ((int64_t)key[col * GROUPS * DIM + group * DIM + d] + ke.offset);
                    const int64_t sum = key_sum[col * GROUPS + group] + (int64_t)DIM * ke.offset;
                    const uint16_t want = reference_product(product, sum, qe.offset,
                                                            qe.scale * ke.scale / out.scale, out);
                    CHECK(actual_qk[(head * ROWS + row) * ALL_ROWS + col] == want);
                }
#ifdef FIXED_PREFILL_QK_STATS
        uint64_t fast, fallback;
        fixed_prefill_qk_stats(&fast, &fallback);
        CHECK(fast == 0 && fallback == (uint64_t)HEADS * ROWS * (ROWS + 1) / 2);
#endif
    }
#endif
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    fixed_prefill_hmx_attention_end(hmx);
    CHECK(fixed_prefill_hmx_attention_begin(hmx) == 0);
    CHECK(fixed_prefill_hmx_qk(hmx, query, ROWS, 0, key, key_sum,
                               encoding(&meta, E_QUERY), encoding(&meta, E_KEY),
                               encoding(&meta, E_QK), actual_qk) == 0);
    CHECK(actual_qk[0] == qk[0]);
    fixed_prefill_hmx_attention_end(hmx);
#endif

    memset(actual_qk, 0x5a, (size_t)SCORE_CODES * 2);
    CHECK(fixed_prefill_hmx_qk(hmx, query, 63, 0, key, key_sum, encoding(&meta, 0),
                               encoding(&meta, 1), encoding(&meta, 2), actual_qk) != 0);
    CHECK(fixed_prefill_hmx_qk(hmx, query, ROWS, 1, key, key_sum, encoding(&meta, 0),
                               encoding(&meta, 1), encoding(&meta, 2), actual_qk) != 0);
    struct fixed_encoding invalid = encoding(&meta, 0);
    invalid.scale = NAN;
    CHECK(fixed_prefill_hmx_qk(hmx, query, ROWS, 0, key, key_sum, invalid,
                               encoding(&meta, 1), encoding(&meta, 2), actual_qk) != 0);
    for (size_t i = 0; i < (size_t)SCORE_CODES; ++i) CHECK(actual_qk[i] == 0x5a5a);
    memset(actual_score, 0x5a, (size_t)SCORE_CODES * 2);
    struct fixed_prefill_qk_postprocess_contract invalid_post = post;
    invalid_post.masked_qk.scale = 0;
    CHECK(fixed_prefill_qk_postprocess(actual_qk, ROWS, 0, &invalid_post, actual_score) != 0);
    CHECK(fixed_prefill_qk_postprocess(NULL, ROWS, 0, &post, actual_score) != 0);
    CHECK(fixed_prefill_qk_postprocess(actual_qk, ROWS - 1, 0, &post, actual_score) != 0);
    CHECK(fixed_prefill_qk_postprocess(actual_qk, ROWS, 1, &post, actual_score) != 0);
#ifdef DECODER_BLOCK_FIXED_T512_SCORE_LUT
    CHECK(fixed_prefill_qk_score_lookup(actual_qk, ROWS, 1, score_table, actual_score) != 0);
    CHECK(fixed_prefill_qk_score_lookup(NULL, ROWS, 0, score_table, actual_score) != 0);
#endif
    invalid_post = post;
    invalid_post.scaled_qk_nfc.scale = DBL_MAX;
    invalid_post.masked_qk.scale = DBL_MIN;
    CHECK(fixed_prefill_qk_postprocess(actual_qk, ROWS, 0, &invalid_post, actual_score) != 0);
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
    for (size_t col = 0; col < 64; ++col)
        probability[(3 * ROWS + 63) * ALL_ROWS + col] = UINT16_MAX;
    for (int case_index = 0; case_index < 2; ++case_index) {
        struct fixed_encoding pe = encoding(&meta, E_PROBABILITY);
        pe.offset = case_index ? -123 : 0;
        CHECK(fixed_prefill_hmx_av(hmx, probability, ROWS, 0, value, pe,
                                   encoding(&meta, E_VALUE), encoding(&meta, E_AV), attention) == 0);
        for (int head = 0; head < 4; ++head)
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
                const uint16_t want = reference_product(product + encoding(&meta, E_VALUE).offset * total,
                    column + (int64_t)visible * encoding(&meta, E_VALUE).offset,
                    pe.offset,
                    encoding(&meta, E_VALUE).scale * pe.scale /
                        encoding(&meta, E_AV).scale,
                    encoding(&meta, E_AV));
                CHECK(attention[row * HIDDEN + head * DIM + d] == want);
            }
    }

    printf("FIXED_PREFILL_ATTENTION qk_codes=%zu score_codes=%zu p16_codes=%zu av_codes=%zu failed=0\n",
           qk_checked, score_checked, p_checked, av_checked);
    fixed_projector_destroy(projector);
    fixed_prefill_hmx_unlock(hmx);
    fixed_prefill_hmx_destroy(hmx);
#ifdef DECODER_BLOCK_FIXED_T512_SCORE_LUT
    free(score_table);
#endif
    free(attention); free(probability_again); free(probability); free(linked_score); free(linked_qk);
    free(actual_score); free(actual_qk);
    free(av); free(value); free(probability_fixture); free(score_fixture); free(qk); free(key_sum); free(key); free(query);
}

int main(int argc, char **argv) {
    CHECK(argc == 2);
    test_fixture(argv[1]);
    return 0;
}
