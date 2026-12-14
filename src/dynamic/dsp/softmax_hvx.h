#ifndef QCS_DECODER_BLOCK_SOFTMAX_HVX_H
#define QCS_DECODER_BLOCK_SOFTMAX_HVX_H
#include <math.h>
#include <stdint.h>
#include <qhmath_hvx/qhmath_hvx.h>

static int decoder_block_softmax_hvx(float *score, unsigned n, float max,
                                     float *scratch, float *result) {
    float sum = 0.0f;
    const unsigned vector_count = n & ~31u;
    if (vector_count) {
        int finite = 1;
        for (unsigned i = 0; i < vector_count; ++i) {
            scratch[i] = score[i] - max;
            if (!isfinite(scratch[i])) finite = 0;
        }
        if (finite) {
            if (qhmath_hvx_exp_af(scratch, score, vector_count)) return -1;
        } else {
            for (unsigned i = 0; i < vector_count; ++i) score[i] = expf(scratch[i]);
        }
        for (unsigned i = 0; i < vector_count; ++i) sum += score[i];
    }
    for (unsigned p = vector_count; p < n; ++p) {
        score[p] = expf(score[p] - max);
        sum += score[p];
    }
    *result = sum;
    return 0;
}
#endif
