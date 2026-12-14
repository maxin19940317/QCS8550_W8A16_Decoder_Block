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
    const struct decoder_block_attn a = {.query = split_query, .key = old_kv[0], .fresh_key = fresh_kv[0],
        .value = old_kv[0], .fresh_value = fresh_kv[0], .n_old = n_old, .n = n, .prefetch = 1,
        .score = split_score, .att = split_att, .status = status};
    memset(split_att, 0xff, sizeof(split_att));
    for (int part = parts - 1; part >= 0; --part) decoder_block_attn_part(&a, part, parts);
    for (int part = 0; part < parts; ++part)
        if (status[part] != DECODER_BLOCK_OK) return 1;
    return memcmp(split_att, want_att, sizeof(split_att)) != 0;
}

static int check_batch(unsigned n, unsigned rows, int mode) {
    static float query_rows[32][DECODER_BLOCK_HIDDEN] __attribute__((aligned(128)));
    static float want[32][DECODER_BLOCK_HIDDEN] __attribute__((aligned(128)));
    static float pair_score[4 * DECODER_BLOCK_BATCH];
    static float quad_score[4 * 3 * DECODER_BLOCK_BATCH];
    static float oct_score[4 * 7 * DECODER_BLOCK_BATCH];
    const unsigned capacity = n + rows - 1;
    for (unsigned p = 0; p <= capacity; ++p)
        for (unsigned d = 0; d < DECODER_BLOCK_KV; ++d)
            fresh_kv[p][d] = p == capacity ? 1e30f : (float)((int)((p * 7 + d * 3) % 19) - 9) * 0.013f;
    int status[4];
    struct decoder_block_attn job = {.key = old_kv[0], .fresh_key = fresh_kv[0],
        .value = old_kv[0], .fresh_value = fresh_kv[0], .prefetch = 1, .score = split_score, .status = status};
    for (unsigned row = 0; row < rows; ++row) {
        for (unsigned i = 0; i < DECODER_BLOCK_HIDDEN; ++i)
            query_rows[row][i] = (float)((int)((i * 11 + row * 3) % 31) - 15) * 0.07f;
        job.query = query_rows[row];
        job.att = want[row];
        job.n = n + row;
        decoder_block_attn_part(&job, 0, 1);
        if (status[0] != DECODER_BLOCK_OK) return 1;
    }
    job.query = job.att = query_rows[0];
    job.n = n;
    job.rows = rows;
    job.pair_score = mode == 1 ? pair_score : NULL;
    job.quad_score = mode == 2 ? quad_score : NULL;
    job.oct_score = mode == 3 ? oct_score : NULL;
    for (int part = 3; part >= 0; --part) {
        decoder_block_attn_part(&job, part, 4);
        if (status[part] != DECODER_BLOCK_OK) return 1;
    }
    return memcmp(query_rows, want, rows * sizeof(want[0])) != 0;
}

static int check_norm(float sum) {
    float actual[64] __attribute__((aligned(128))), expected[64];
    struct decoder_block_attn job = {.normalize_hvx = 1};
    for (int i = 0; i < 64; ++i) {
        actual[i] = (float)(i - 31) * (sum < 1.0f ? sum : 0.013f);
        expected[i] = actual[i] / sum;
    }
    decoder_block_attn_normalize(&job, 0, actual, sum);
    if (sum <= 1.0f || sum > 512.0f) return memcmp(actual, expected, sizeof(actual)) != 0;
    for (int i = 0; i < 64; ++i)
        if (!isfinite(actual[i]) || fabsf(actual[i] - expected[i]) > 5e-7f * fabsf(expected[i]))
            return 1;
    return 0;
}

#ifdef DECODER_BLOCK_T512_AV16_SCALAR
static float av_scores[DECODER_BLOCK_HEADS][64][DECODER_BLOCK_BATCH] __attribute__((aligned(128)));
static float av_output[64][DECODER_BLOCK_HIDDEN] __attribute__((aligned(128)));
static int16_t av_values[DECODER_BLOCK_BATCH][DECODER_BLOCK_KV] __attribute__((aligned(128)));
static float av_scales[DECODER_BLOCK_BATCH / 32][DECODER_BLOCK_KV] __attribute__((aligned(128)));

static int check_av16(void) {
    uint16_t code;
    for (unsigned i = 0; i <= 65535; ++i) {
        const float samples[] = {i / 65535.0f, (i + 0.499f) / 65535.0f,
                                 (i + 0.5f) / 65535.0f, (i + 0.501f) / 65535.0f};
        for (unsigned j = 0; j < sizeof(samples) / sizeof(samples[0]); ++j) {
            const float x = samples[j] * 65535.0f;
            const unsigned expected = x >= 65535.0f ? 65535u : (unsigned)roundf(x);
            if (decoder_block_av16_probability(samples[j], &code) || code != expected) return 1;
        }
    }
    if (decoder_block_av16_probability(NAN, &code) == DECODER_BLOCK_OK ||
        decoder_block_av16_probability(-1.0f, &code) == DECODER_BLOCK_OK ||
        decoder_block_av16_probability(1.00001f, &code) || code != UINT16_MAX) return 1;
    for (unsigned p = 0; p < DECODER_BLOCK_BATCH; ++p)
        for (int d = 0; d < DECODER_BLOCK_KV; ++d) {
            fresh_kv[p][d] = (float)((int)((p * 7 + d * 3) % 29) - 14) * 0.02f;
            av_values[p][d] = (int16_t)((int)((p * 17 + d * 11) % 101) - 50);
        }
    for (int panel = 0; panel < DECODER_BLOCK_BATCH / 32; ++panel)
        for (int d = 0; d < DECODER_BLOCK_KV; ++d)
            av_scales[panel][d] = 0.003f * (1 + (panel + d) % 3);
    for (int r = 0; r < 64; ++r)
        for (int p = 0; p < DECODER_BLOCK_BATCH; ++p)
            av_scores[0][r][p] = (float)((r * 3 + p * 5) % 17 - 8) * 0.07f;
    struct decoder_block_attn job = {.fresh_value = fresh_kv[0], .n = 33,
        .qk16_scores = av_scores[0][0], .av16_values = av_values[0],
        .av16_scales = av_scales[0], .att = av_output[0]};
    const unsigned rows[] = {0, 30, 31, 32, 63};
    float expected[5][64];
    for (int i = 0; i < 5; ++i) {
        const unsigned row = rows[i], n = 33 + row, complete = n / 32 * 32;
        const float *s = av_scores[0][row];
        float max = -1e30f, weights[512], sum = 0.0f;
        for (unsigned p = 0; p < n; ++p) if (s[p] > max) max = s[p];
        for (unsigned p = 0; p < n; ++p) { weights[p] = expf(s[p] - max); sum += weights[p]; }
        for (int d = 0; d < 64; ++d) {
            float value = 0.0f;
            for (unsigned panel = 0; panel < complete; panel += 32) {
                int64_t dot = 0;
                for (unsigned p = panel; p < panel + 32; ++p)
                    dot += (int64_t)roundf(weights[p] * 65535.0f) * av_values[p][d];
                value += (float)dot * (av_scales[panel / 32][d] / 65535.0f);
            }
            for (unsigned p = complete; p < n; ++p) value += weights[p] * fresh_kv[p][d];
            expected[i][d] = value / sum;
        }
    }
    if (decoder_block_av16_scalar(&job, 0, 0, 0)) return 1;
    for (int i = 0; i < 5; ++i)
        for (int d = 0; d < 64; ++d)
            if (fabsf(av_output[rows[i]][d] - expected[i][d]) > 1e-6f) return 1;
    float saved[64];
    memcpy(saved, av_output[0], sizeof(saved));
    for (int p = 0; p < DECODER_BLOCK_BATCH; ++p)
        av_scores[0][0][p] = (float)((p * 5) % 17 - 8) * 0.07f;
    for (int p = 33; p < DECODER_BLOCK_BATCH; ++p) fresh_kv[p][0] = 1e30f;
    for (int p = 32; p < 64; ++p) av_values[p][0] = 32767;
    av_scales[1][0] = 1e20f;
    if (decoder_block_av16_scalar(&job, 0, 0, 0)) return 1;
    return memcmp(saved, av_output[0], sizeof(saved)) != 0;
}
#endif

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
    const unsigned batch_shapes[][2] = {
        {63, 2}, {64, 2}, {65, 3}, {66, 2}, {71, 8}, {72, 9}, {481, 32}, {512, 1},
    };
    int batch_cases = 0, batch_failed = 0;
    for (unsigned i = 0; i < sizeof(batch_shapes) / sizeof(batch_shapes[0]); ++i)
        for (int mode = 0; mode < 4; ++mode, ++batch_cases)
            if (check_batch(batch_shapes[i][0], batch_shapes[i][1], mode)) {
                printf("FAIL batch n=%u rows=%u mode=%d\n", batch_shapes[i][0], batch_shapes[i][1], mode);
                ++batch_failed;
            }
    printf("attn_batch cases=%d failed=%d\n", batch_cases, batch_failed);
    const float sums[] = {0x1p-126f, 0.5f, 1.0f, 1.0001f, 1.7f, 63.99f, 255.5f, 512.0f, 513.0f};
    int norm_failed = 0;
    for (unsigned i = 0; i < sizeof(sums) / sizeof(sums[0]); ++i)
        norm_failed += check_norm(sums[i]);
    printf("attn_norm cases=9 failed=%d\n", norm_failed);
#ifdef DECODER_BLOCK_T512_AV16_SCALAR
    const int av16_failed = check_av16();
    printf("attn_av16_scalar cases=1 failed=%d\n", av16_failed);
#else
    const int av16_failed = 0;
#endif
    return failed != 0 || split_failed != 0 || batch_failed != 0 || norm_failed != 0 || av16_failed;
}
