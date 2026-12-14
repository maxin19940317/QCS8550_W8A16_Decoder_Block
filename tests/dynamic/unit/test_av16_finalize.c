#include "attention_split.h"
#include <float.h>
#include <stdio.h>
#include <string.h>

static float scores[DECODER_BLOCK_HEADS][64][512] __attribute__((aligned(128)));
static float values[512][DECODER_BLOCK_KV] __attribute__((aligned(128)));
static float output[64][DECODER_BLOCK_HIDDEN] __attribute__((aligned(128)));
static float sums[DECODER_BLOCK_HEADS][64] __attribute__((aligned(128)));
static float expected_output[64][DECODER_BLOCK_HIDDEN] __attribute__((aligned(128)));
static float scratch[4][DECODER_BLOCK_CAPACITY] __attribute__((aligned(128)));

static void reset_output(void) {
    for (int r = 0; r < 64; ++r)
        for (int h = 0; h < DECODER_BLOCK_HEADS; ++h)
            for (int d = 0; d < DECODER_BLOCK_HEAD; ++d)
                output[r][h * DECODER_BLOCK_HEAD + d] = (float)(r + h - d) * 0.003f;
}

static int check(unsigned first, int head) {
    const unsigned offset = head / 7 * DECODER_BLOCK_HEAD;
    struct decoder_block_attn job = {.fresh_value = values[0], .n = first + 1,
        .qk16_scores = scores[0][0], .att = output[0], .av16_sums = sums[0], .normalize_hvx = 1};
    reset_output();
    if (decoder_block_av16_finalize(&job, 0, head, offset)) return 1;
    for (unsigned r = 0; r < 64; ++r) {
        const unsigned n = first + r + 1, complete = n / 32 * 32;
        for (int d = 0; d < DECODER_BLOCK_HEAD; ++d) {
            float expected = (float)((int)r + head - d) * 0.003f;
            for (unsigned p = complete; p < n; ++p)
                expected += scores[head][r][p] * values[p][offset + d];
            expected /= sums[head][r];
            const float actual = output[r][head * DECODER_BLOCK_HEAD + d];
            if (!isfinite(actual) || fabsf(actual - expected) > 2e-6f * (1.0f + fabsf(expected))) {
                printf("difference first=%u head=%d row=%u d=%d actual=%g expected=%g\n",
                       first, head, r, d, actual, expected);
                return 1;
            }
        }
    }
    float saved[64];
    memcpy(saved, output[0] + head * DECODER_BLOCK_HEAD, sizeof(saved));
    for (unsigned p = first + 1; p < 512; ++p) values[p][offset] = 10000.0f;
    reset_output();
    if (decoder_block_av16_finalize(&job, 0, head, offset)) return 1;
    if (memcmp(saved, output[0] + head * DECODER_BLOCK_HEAD, sizeof(saved))) return 1;
    return 0;
}

int main(void) {
    for (int h = 0; h < DECODER_BLOCK_HEADS; ++h)
        for (int r = 0; r < 64; ++r) {
            sums[h][r] = r % 2 ? 1.0f : 2.5f;
            for (int p = 0; p < 512; ++p)
                scores[h][r][p] = (float)((p + r) % 17) * 0.01f;
        }
    for (int p = 0; p < 512; ++p)
        for (int d = 0; d < DECODER_BLOCK_KV; ++d)
            values[p][d] = (float)((p * 7 + d * 3) % 29 - 14) * 0.02f;
    int failed = check(0, 0) + check(448, 7);
    int status[4];
    struct decoder_block_attn job = {.fresh_value = values[0], .n = 1,
        .qk16_scores = scores[0][0], .att = output[0], .av16_sums = sums[0], .normalize_hvx = 1,
        .av16_finalize = 1, .score = scratch[0], .status = status};
    reset_output();
    for (int h = 0; h < DECODER_BLOCK_HEADS; ++h)
        if (decoder_block_av16_finalize(&job, 0, h, h / 7 * DECODER_BLOCK_HEAD)) ++failed;
    memcpy(expected_output, output, sizeof(output));
    reset_output();
    for (int part = 3; part >= 0; --part) {
        decoder_block_attn_part(&job, part, 4);
        if (status[part] != DECODER_BLOCK_OK) ++failed;
    }
    if (memcmp(expected_output, output, sizeof(output))) {
        puts("worker split differs from serial");
        ++failed;
    }
    sums[0][0] = NAN;
    if (decoder_block_av16_finalize(&job, 0, 0, 0) != DECODER_BLOCK_BLOCK_NUMERIC) {
        puts("nonfinite sum accepted");
        ++failed;
    }
    sums[0][0] = 1;
    output[0][0] = INFINITY;
    if (decoder_block_av16_finalize(&job, 0, 0, 0) != DECODER_BLOCK_BLOCK_NUMERIC) {
        puts("nonfinite prefix accepted");
        ++failed;
    }
    reset_output();
    scores[0][1][0] = scores[0][1][1] = 1.0f;
    values[0][0] = values[1][0] = FLT_MAX;
    if (decoder_block_av16_finalize(&job, 0, 0, 0) != DECODER_BLOCK_BLOCK_NUMERIC) {
        puts("overflow accepted");
        ++failed;
    }
    printf("av16_finalize cases=6 failed=%d\n", failed);
    return failed != 0;
}
