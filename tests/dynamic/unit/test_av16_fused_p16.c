#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef AV16_PROFILE_TEST
static uint64_t fake_clock;
static uint64_t test_clock(void) { return ++fake_clock; }
#define DECODER_BLOCK_AV16_DETAIL_CLOCK() test_clock()
#define HAP_perf_get_qtimer_count() test_clock()
#endif

#ifndef AV16_QHMATH_REAL
static int fail_exp;
static int inject_kind;
static unsigned inject_index;
int32_t qhmath_hvx_exp_af(float *restrict input, float *restrict output, uint32_t size) {
    if (fail_exp) return -1;
    for (uint32_t i = 0; i < size; ++i) output[i] = expf(input[i]);
    if (inject_kind && inject_index < size)
        output[inject_index] = inject_kind == 1 ? NAN : inject_kind == 2 ? INFINITY : -1.0f;
    return 0;
}
#endif

#include "attention_split.h"

static float score[512] __attribute__((aligned(128)));
static float scratch[4 * 512] __attribute__((aligned(128)));
static uint16_t probability[512] __attribute__((aligned(128)));

int main(void) {
#ifdef DECODER_BLOCK_PROFILE
    uint64_t calls[4 * DECODER_BLOCK_EXP_KINDS] = {0}, skippable[4 * DECODER_BLOCK_EXP_KINDS] = {0};
#endif
#ifdef AV16_DETAIL_TEST
    uint64_t detail[DECODER_AV16_DETAIL_WORKERS][DECODER_AV16_DETAIL_FIELDS] = {{0}};
#endif
    struct decoder_block_attn job = {.softmax_scratch = scratch
#ifdef DECODER_BLOCK_PROFILE
        , .exp_calls = calls, .exp_skippable = skippable
#endif
#ifdef AV16_DETAIL_TEST
        , .av16_detail = detail[0]
#endif
    };
    int failed = 0;
    float worst = 0;
    uint64_t digest = UINT64_C(14695981039346656037);
    for (unsigned n = 1; n <= 512; ++n) {
        float max = -1e30f, expected = 0;
        for (unsigned i = 0; i < 512; ++i) {
            score[i] = i < n ? (float)((int)((i * 13 + n * 7) % 79) - 39) * 0.125f : NAN;
            probability[i] = 12345;
            if (i < n && score[i] > max) max = score[i];
        }
        for (unsigned i = 0; i < n; ++i) expected += expf(score[i] - max);
        float sum;
        if (decoder_block_av16_fused_weights(&job, 0, score, n, probability, &sum)) { ++failed; continue; }
        const float rel = fabsf(sum - expected) / expected;
        if (rel > worst) worst = rel;
        if (rel > 1e-5f) ++failed;
        uint32_t bits;
        memcpy(&bits, &sum, sizeof(bits));
        digest = (digest ^ bits) * UINT64_C(1099511628211);
        for (unsigned i = 0; i < n; ++i) {
            memcpy(&bits, score + i, sizeof(bits));
            digest = (digest ^ bits) * UINT64_C(1099511628211);
        }
        for (unsigned i = 0; i < n / 32 * 32; ++i) {
            uint16_t scalar;
            if (decoder_block_av16_probability(score[i], &scalar) ||
                abs((int)probability[i] - (int)scalar) > 1) ++failed;
            digest = (digest ^ probability[i]) * UINT64_C(1099511628211);
        }
        for (unsigned i = n / 32 * 32; i < 512; ++i)
            if (probability[i] != 12345) ++failed;
        for (unsigned i = n; i < 512; ++i) if (!isnan(score[i])) ++failed;
    }
#ifdef AV16_DETAIL_TEST
    if (detail[0][DECODER_AV16_DETAIL_ROWS] != 512 ||
        detail[0][DECODER_AV16_DETAIL_SHORT_ROWS] != 63 ||
        detail[0][DECODER_AV16_DETAIL_LONG_ROWS] != 449 ||
        detail[0][DECODER_AV16_DETAIL_ELEMENTS] != 131328 ||
        detail[0][DECODER_AV16_DETAIL_TAIL_ELEMENTS] != 6944 ||
        detail[0][DECODER_AV16_DETAIL_FALLBACK_ROWS] != 0 ||
        detail[0][DECODER_AV16_DETAIL_TOTAL] != 63 * 2 + 449 * 5 ||
        detail[0][DECODER_AV16_DETAIL_MAX] != 512 ||
        detail[0][DECODER_AV16_DETAIL_QH] != 449 ||
        detail[1][DECODER_AV16_DETAIL_ROWS] != 0) {
        puts("detail counters failed"); ++failed;
    }
    for (unsigned i = 0; i < 512; ++i) score[i] = -1;
    float isolated_sum;
    if (decoder_block_av16_fused_weights(&job, 1, score, 64, probability, &isolated_sum) ||
        detail[1][DECODER_AV16_DETAIL_ROWS] != 1 || detail[0][DECODER_AV16_DETAIL_ROWS] != 512) {
        puts("detail worker isolation failed"); ++failed;
    }
    memset(detail[1], 0, sizeof(detail[1]));
    if (detail[1][DECODER_AV16_DETAIL_ROWS] != 0 || detail[0][DECODER_AV16_DETAIL_ROWS] != 512) {
        puts("detail reset failed"); ++failed;
    }
#endif
    for (int i = 0; i < 512; ++i) score[i] = -1;
    float sum;
#ifndef AV16_QHMATH_REAL
    fail_exp = 1;
    if (decoder_block_av16_fused_weights(&job, 0, score, 512, probability, &sum) !=
        DECODER_BLOCK_BLOCK_NUMERIC) { puts("qh failure accepted"); ++failed; }
    fail_exp = 0;
    for (int kind = 1; kind <= 3; ++kind) {
        for (int pos = 0; pos <= 64; pos += 64) {
            for (int i = 0; i < 512; ++i) score[i] = -1;
            inject_kind = kind;
            inject_index = (unsigned)pos;
            if (decoder_block_av16_fused_weights(&job, 0, score, 96, probability, &sum) !=
                DECODER_BLOCK_BLOCK_NUMERIC) { puts("invalid qh output accepted"); ++failed; }
        }
    }
    inject_kind = 0;
#endif
    score[0] = NAN;
    if (decoder_block_av16_fused_weights(&job, 0, score, 512, probability, &sum) !=
        DECODER_BLOCK_BLOCK_NUMERIC) { puts("NaN accepted"); ++failed; }
    for (int i = 0; i < 512; ++i) score[i] = -1;
    score[0] = -INFINITY;
    if (decoder_block_av16_fused_weights(&job, 0, score, 512, probability, &sum) ||
        probability[0] != 0 || !isfinite(sum) || sum <= 0) {
        puts("negative infinity fallback failed"); ++failed;
    }
#ifdef AV16_DETAIL_TEST
    if (detail[0][DECODER_AV16_DETAIL_FALLBACK_ROWS] != 1 ||
        detail[0][DECODER_AV16_DETAIL_FALLBACK] != 1) {
        puts("detail fallback failed"); ++failed;
    }
#endif
    for (int i = 0; i < 512; ++i) score[i] = -1;
    score[0] = INFINITY;
    if (decoder_block_av16_fused_weights(&job, 0, score, 512, probability, &sum) !=
        DECODER_BLOCK_BLOCK_NUMERIC) { puts("positive infinity accepted"); ++failed; }
    printf("av16_fused_p16 shapes=512 worst=%g hash=%016llx failed=%d\n",
           worst, (unsigned long long)digest, failed);
    return failed != 0;
}
