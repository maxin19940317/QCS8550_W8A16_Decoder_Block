// SwiGLU and the A16 quantization of its result, split over the linear workers. The arithmetic is the
// scalar expression and decoder_quant_amax/decoder_quantize_values of the single-thread path; only the assignment differs.
#ifndef QCS_DECODER_BLOCK_FFN_MID_H
#define QCS_DECODER_BLOCK_FFN_MID_H
#include "decoder_block.h"
#include "kernels.h"
#include <math.h>

enum {
    DECODER_BLOCK_FF_TOKENS,    // each part owns whole tokens: SwiGLU, amax, quantization
    DECODER_BLOCK_FF_SWIGLU,    // one row split by element: SwiGLU and the local amax
    DECODER_BLOCK_FF_QUANTIZE,  // same split, quantizing with the merged amax in bits[0]
};

struct decoder_block_ff {
    int phase, tokens;
    float *z;        // tokens * DECODER_BLOCK_FFN values; gate on entry, product on return
    const float *u;  // tokens * DECODER_BLOCK_FFN values
    int16_t *aq;     // tokens * DECODER_BLOCK_FFN values
    float *scale;    // per token, or per part in DECODER_BLOCK_FF_QUANTIZE (all parts write the same value)
    uint32_t *bits;  // amax bits per token or per part; UINT32_MAX marks a non-finite value
};

static void decoder_block_swiglu(float *z, const float *u, int n) {
    for (int i = 0; i < n; ++i) z[i] = z[i] / (1.0f + expf(-z[i])) * u[i];
}

// DECODER_BLOCK_FFN / parts must be a multiple of 32.
static void decoder_block_ff_part(const struct decoder_block_ff *f, int part, int parts) {
    const int n = DECODER_BLOCK_FFN / parts, begin = part * n;
    if (f->phase == DECODER_BLOCK_FF_TOKENS) {
        for (int t = part; t < f->tokens; t += parts) {
            const size_t at = (size_t)t * DECODER_BLOCK_FFN;
            decoder_block_swiglu(f->z + at, f->u + at, DECODER_BLOCK_FFN);
            f->bits[t] = decoder_quant_amax(f->z + at, DECODER_BLOCK_FFN);
            if (f->bits[t] != UINT32_MAX)
                decoder_quantize_values(f->z + at, f->bits[t], DECODER_BLOCK_FFN, f->aq + at, &f->scale[t]);
        }
    } else if (f->phase == DECODER_BLOCK_FF_SWIGLU) {
        decoder_block_swiglu(f->z + begin, f->u + begin, n);
        f->bits[part] = decoder_quant_amax(f->z + begin, n);
    } else {
        decoder_quantize_values(f->z + begin, f->bits[0], n, f->aq + begin, &f->scale[part]);
    }
}
#endif
