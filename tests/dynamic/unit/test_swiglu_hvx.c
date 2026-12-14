#include "swiglu_hvx.h"
#include "softmax_hvx.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { MAX_N = 4864, MAX_SCRATCH = MAX_N / 2 };

static uint32_t state = 0x91e10da5u;

static uint32_t next_random(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static float uniform(float low, float high) {
    const float unit = (float)(next_random() & 0x00ffffffu) * (1.0f / 16777216.0f);
    return low + unit * (high - low);
}

static int run_case(int n, int scratch_count, int reciprocal, int extreme) {
    float *gate = memalign(128, MAX_N * sizeof(float));
    float *up = memalign(128, MAX_N * sizeof(float));
    float *reference = memalign(128, MAX_N * sizeof(float));
    float *scratch = memalign(128, MAX_SCRATCH * sizeof(float));
    if (!gate || !up || !reference || !scratch) return 1;
    for (int i = 0; i < n; ++i) {
        gate[i] = uniform(-12.0f, 12.0f);
        up[i] = uniform(-2.0f, 2.0f);
        if (extreme && i == 0) gate[i] = -33.0f;
        if (extreme && i == 1) gate[i] = 33.0f;
        if (extreme && i == 2) gate[i] = -0.0f;
        reference[i] = gate[i] / (1.0f + expf(-gate[i])) * up[i];
    }
    const int status = decoder_block_swiglu_hvx(gate, up, n, scratch, scratch_count, reciprocal, NULL);
    double diff = 0.0, norm = 0.0;
    float max_abs = 0.0f;
    int failed = status != 0;
    for (int i = 0; i < n; ++i) {
        const float error = fabsf(gate[i] - reference[i]);
        if (!isfinite(gate[i])) failed = 1;
        if (error > max_abs) max_abs = error;
        diff += (double)error * error;
        norm += (double)reference[i] * reference[i];
    }
    const double relative = sqrt(diff / norm);
    printf("SWIGLU_HVX n=%d scratch=%d reciprocal=%d extreme=%d status=%d relative=%.9g max_abs=%.9g\n",
           n, scratch_count, reciprocal, extreme, status, relative, max_abs);
    failed |= relative > 2e-6 || max_abs > 2e-5f;
    free(scratch);
    free(reference);
    free(up);
    free(gate);
    return failed;
}

static int softmax_case(unsigned n, int special) {
    float score[513] __attribute__((aligned(128)));
    float scratch[512] __attribute__((aligned(128)));
    float reference[512], sum = 0.0f, want_sum = 0.0f;
    for (unsigned i = 0; i < n; ++i) {
        score[i] = uniform(-100.0f, 0.0f);
        if (special && i == 3) score[i] = -INFINITY;
        reference[i] = expf(score[i]);
        want_sum += reference[i];
    }
    score[n] = 12345.0f;
    const int status = decoder_block_softmax_hvx(score, n, 0.0f, scratch, &sum);
    int failed = status != 0 || score[n] != 12345.0f;
    for (unsigned i = 0; i < n; ++i) {
        if (!isfinite(score[i]) || fabsf(score[i] - reference[i]) > 2e-6f)
            failed = 1;
    }
    if (fabsf(sum - want_sum) > 2e-6f * want_sum + 1e-7f) failed = 1;
    printf("SOFTMAX_HVX n=%u special=%d status=%d sum=%.9g want=%.9g\n",
           n, special, status, sum, want_sum);
    return failed;
}

int main(void) {
    int failed = 0;
    failed |= run_case(32, 32, 0, 0);
    failed |= run_case(64, 32, 0, 0);
    failed |= run_case(1216, 608, 0, 0);
    failed |= run_case(4864, 2432, 0, 0);
    failed |= run_case(32, 32, 1, 0);
    failed |= run_case(64, 64, 1, 0);
    failed |= run_case(1216, 608, 1, 1);
    failed |= run_case(4864, 2432, 1, 0);
    static const unsigned sizes[] = {1, 31, 32, 33, 63, 64, 65, 255, 511, 512};
    for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i)
        failed |= softmax_case(sizes[i], 0);
    failed |= softmax_case(64, 1);
    if (failed) return 1;
    puts("SWIGLU_HVX PASS");
    return 0;
}
