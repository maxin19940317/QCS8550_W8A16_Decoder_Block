#include "attention_split.h"
#include <stdio.h>
#include <stdlib.h>

static float weights[512] __attribute__((aligned(128)));
static uint16_t result[512] __attribute__((aligned(128)));
static float scores[64][512] __attribute__((aligned(128)));
static uint16_t panel_codes[64][512] __attribute__((aligned(128)));
static float sums[64];

static int integrated(unsigned first) {
    for (unsigned r = 0; r < 64; ++r)
        for (unsigned p = 0; p < 512; ++p) {
            scores[r][p] = p < first + r + 1 ? -(float)((r * 7 + p * 3) % 31) * 0.125f : NAN;
            panel_codes[r][p] = 12345;
        }
    struct decoder_block_attn job = {.qk16_scores = scores[0], .av16_sums = sums,
        .av16_probability = panel_codes[0], .n = first + 1};
    if (decoder_block_av16_softmax(&job, 0, 0)) return 1;
    for (unsigned r = 0; r < 64; ++r) {
        const unsigned n = first + r + 1, complete = n / 32 * 32;
        if (!(sums[r] > 0) || !isfinite(sums[r])) return 1;
        for (unsigned p = 0; p < complete; ++p) {
            uint16_t expected;
            if (decoder_block_av16_probability(scores[r][p], &expected) ||
                abs((int)panel_codes[r][p] - (int)expected) > 1) return 1;
        }
        for (unsigned p = complete; p < 512; ++p)
            if (panel_codes[r][p] != 12345) return 1;
    }
    return 0;
}

int main(void) {
    int failed = 0, worst = 0;
    const float offsets[] = {0.0f, 0.499f, 0.5f, 0.501f};
    for (unsigned j = 0; j < sizeof(offsets) / sizeof(offsets[0]); ++j) {
        for (unsigned base = 0; base < 65536; base += 512) {
            for (unsigned i = 0; i < 512; ++i)
                weights[i] = (base + i + offsets[j]) / 65535.0f;
            if (decoder_block_av16_probability_hvx(weights, 512, result)) return 1;
            for (int i = 0; i < 512; ++i) {
                uint16_t expected;
                if (decoder_block_av16_probability(weights[i], &expected)) return 1;
                const int error = abs((int)expected - (int)result[i]);
                if (error > worst) worst = error;
                if (error > 1) ++failed;
            }
        }
    }
    for (int i = 0; i < 512; ++i) weights[i] = i % 2 ? 1.00001f : -0.0f;
    if (decoder_block_av16_probability_hvx(weights, 512, result)) ++failed;
    for (int i = 0; i < 512; ++i)
        if (result[i] != (i % 2 ? UINT16_MAX : 0)) ++failed;
    const float bad[] = {NAN, INFINITY, -INFINITY, -1.0f};
    for (int i = 0; i < 4; ++i) {
        weights[17] = bad[i];
        if (decoder_block_av16_probability_hvx(weights, 512, result) != DECODER_BLOCK_BLOCK_NUMERIC) ++failed;
    }
    failed += integrated(0) + integrated(448);
    printf("av16_p16_hvx worst=%d failed=%d\n", worst, failed);
    return failed != 0;
}
