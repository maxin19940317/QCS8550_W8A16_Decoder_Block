// hexagon-sim test of row selection, tails and the old/fresh boundary.
// Small integer inputs give an exact scalar reference. qf32 sums are not exact, so values are
// compared within 1e-5 of the summed magnitudes; a wrong or missing row differs by far more.
#include "attention_hvx.h"
#include "attention_split.h"
#include <math.h>
#include <stdio.h>

enum { ROWS = 4096 };
static float old_kv[ROWS][128] __attribute__((aligned(128)));
static float fresh_kv[ROWS][128] __attribute__((aligned(128)));
static float score[ROWS], weight[ROWS], query[64] __attribute__((aligned(128)));
static float att[64] __attribute__((aligned(128)));

static int check(unsigned n_old, unsigned n, unsigned offset, int prefetch) {
    // Rows that must not be read hold a large value.
    for (unsigned p = 0; p < ROWS; ++p)
        for (unsigned d = 0; d < 128; ++d) {
            old_kv[p][d] = p < n_old && p < n ? (float)((int)((p * 7 + d * 3) % 9) - 4) : 1e30f;
            fresh_kv[p][d] = p + n_old < n ? (float)((int)((p * 5 + d + 1) % 7) - 3) : 1e30f;
        }
    for (unsigned p = 0; p < n; ++p) weight[p] = (float)(p % 3);
    const float max = decoder_block_qk_hvx(query, old_kv[0], fresh_kv[0], n_old, n, offset, score, prefetch);
    float want_max = -1e30f;
    for (unsigned p = 0; p < n; ++p) {
        const float *k = decoder_block_kv_row(old_kv[0], fresh_kv[0], n_old, p, offset);
        float dot = 0, mag = 0;
        for (int d = 0; d < 64; ++d) { dot += query[d] * k[d]; mag += fabsf(query[d] * k[d]); }
        dot *= 0.125f;
        if (!(fabsf(dot - score[p]) <= 1e-5f * mag * 0.125f + 1e-30f)) { printf("qk p=%u got=%.9g want=%.9g\n", p, score[p], dot); return 1; }
        if (score[p] > want_max) want_max = score[p];
    }
    if (max != want_max) return 1;
    decoder_block_av_hvx(old_kv[0], fresh_kv[0], n_old, n, offset, weight, att, prefetch);
    for (int d = 0; d < 64; ++d) {
        float sum = 0, mag = 0;
        for (unsigned p = 0; p < n; ++p) {
            const float term = weight[p] * decoder_block_kv_row(old_kv[0], fresh_kv[0], n_old, p, offset)[d];
            sum += term;
            mag += fabsf(term);
        }
        if (!(fabsf(sum - att[d]) <= 1e-5f * mag + 1e-30f)) { printf("av d=%d got=%.9g want=%.9g\n", d, att[d], sum); return 1; }
    }
    return 0;
}

static float split_query[DECODER_BLOCK_HIDDEN] __attribute__((aligned(128)));
static float split_att[DECODER_BLOCK_HIDDEN] __attribute__((aligned(128)));
static float want_att[DECODER_BLOCK_HIDDEN] __attribute__((aligned(128)));
static float split_score[4 * DECODER_BLOCK_CAPACITY];

// The split must reproduce the single-thread loop of the block byte for byte. Parts run one after
// another here; they share no writable state.
static int check_split(unsigned n_old, unsigned n, int parts) {
    for (unsigned p = 0; p < ROWS; ++p)
        for (unsigned d = 0; d < 128; ++d) {
            old_kv[p][d] = p < n_old ? (float)((int)((p * 7 + d * 3) % 9) - 4) * 0.013f : 1e30f;
            fresh_kv[p][d] = p + n_old < n ? (float)((int)((p * 5 + d + 1) % 7) - 3) * 0.017f : 1e30f;
        }
    for (int i = 0; i < DECODER_BLOCK_HIDDEN; ++i) split_query[i] = (float)((i * 11) % 13 - 6) * 0.07f;
    for (int h = 0; h < DECODER_BLOCK_HEADS; ++h) {
        const unsigned offset = h / 7 * DECODER_BLOCK_HEAD;
        const float max = decoder_block_qk_hvx(split_query + h * 64, old_kv[0], fresh_kv[0], n_old, n, offset, score, 1);
        float sum = 0;
        for (unsigned p = 0; p < n; ++p) {
            score[p] = expf(score[p] - max);
            sum += score[p];
        }
        decoder_block_av_hvx(old_kv[0], fresh_kv[0], n_old, n, offset, score, want_att + h * 64, 1);
        for (int d = 0; d < 64; ++d) want_att[h * 64 + d] /= sum;
    }
    int status[4] = {-1, -1, -1, -1};
    const struct decoder_block_attn a = {split_query, old_kv[0], fresh_kv[0], old_kv[0], fresh_kv[0],
                                         n_old, n, 1, split_score, split_att, status};
    memset(split_att, 0xff, sizeof(split_att));
    for (int part = parts - 1; part >= 0; --part) decoder_block_attn_part(&a, part, parts);
    for (int part = 0; part < parts; ++part)
        if (status[part] != DECODER_BLOCK_OK) return 1;
    return memcmp(split_att, want_att, sizeof(split_att)) != 0;
}

int main(void) {
    static const unsigned shapes[][2] = {  // {n_old, n}
        {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {0, 512}, {1, 2}, {2, 5}, {3, 10}, {4, 8},
        {254, 255}, {254, 261}, {256, 257}, {3968, 3969}, {3968, 4096}, {4095, 4096},
    };
    for (int i = 0; i < 64; ++i) query[i] = (float)(i % 5 - 2);
    int failed = 0, cases = 0;
    for (unsigned s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s)
        for (unsigned offset = 0; offset <= 64; offset += 64)
            for (int prefetch = 0; prefetch < 2; ++prefetch, ++cases)
                if (check(shapes[s][0], shapes[s][1], offset, prefetch)) {
                    printf("FAIL n_old=%u n=%u offset=%u prefetch=%d\n",
                           shapes[s][0], shapes[s][1], offset, prefetch);
                    ++failed;
                }
    printf("attn_hvx cases=%d failed=%d\n", cases, failed);
    static const unsigned split_shapes[][2] = {{0, 1}, {0, 65}, {254, 261}, {3968, 3969}};
    int split_failed = 0, split_cases = 0;
    for (unsigned s = 0; s < sizeof(split_shapes) / sizeof(split_shapes[0]); ++s)
        for (int parts = 1; parts <= 4; parts += 3, ++split_cases)
            if (check_split(split_shapes[s][0], split_shapes[s][1], parts)) {
                printf("FAIL split n_old=%u n=%u parts=%d\n", split_shapes[s][0], split_shapes[s][1], parts);
                ++split_failed;
            }
    printf("attn_split cases=%d failed=%d\n", split_cases, split_failed);
    return failed != 0 || split_failed != 0;
}
