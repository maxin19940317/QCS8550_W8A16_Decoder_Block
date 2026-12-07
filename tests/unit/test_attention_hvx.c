// hexagon-sim test of row selection, tails and the old/fresh boundary.
// Small integer inputs give an exact scalar reference. qf32 sums are not exact, so values are
// compared within 1e-5 of the summed magnitudes; a wrong or missing row differs by far more.
#include "attention_hvx.h"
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
    return failed != 0;
}
