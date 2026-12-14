#include <math.h>
#include <stdint.h>
#include <stdio.h>

static int fail_exp;
int32_t qhmath_hvx_exp_af(float *restrict input, float *restrict output, uint32_t size) {
    if (fail_exp) return -1;
    for (uint32_t i = 0; i < size; ++i) output[i] = expf(input[i]);
    return 0;
}

#include "softmax_hvx.h"

int main(void) {
    float score[65], scratch[64], sum = -1.0f;
    for (unsigned i = 0; i < 65; ++i) score[i] = (float)i * -0.125f;
    fail_exp = 1;
    if (decoder_block_softmax_hvx(score, 64, 0.0f, scratch, &sum) == 0 || sum != -1.0f)
        return 1;
    fail_exp = 0;
    score[3] = -INFINITY;
    if (decoder_block_softmax_hvx(score, 65, 0.0f, scratch, &sum) ||
        !isfinite(sum) || sum <= 0.0f || score[3] != 0.0f)
        return 1;
    puts("SOFTMAX_HVX_HOST PASS");
    return 0;
}
