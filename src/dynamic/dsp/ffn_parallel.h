// SwiGLU and the A16 quantization of its result, split over the linear workers. The arithmetic is the
// scalar expression and decoder_quant_amax/decoder_quantize_values of the single-thread path; only the assignment differs.
#ifndef QCS_DECODER_BLOCK_FFN_MID_H
#define QCS_DECODER_BLOCK_FFN_MID_H
#include "decoder_block.h"
#include "kernels.h"
#ifdef DECODER_BLOCK_SWIGLU_HVX_ENABLED
#include "swiglu_hvx.h"
#endif
#include <math.h>
#include <string.h>

enum {
    DECODER_BLOCK_FF_TOKENS,    // each part owns whole tokens: SwiGLU, amax, quantization
    DECODER_BLOCK_FF_SWIGLU,    // one row split by element: SwiGLU and the local amax
    DECODER_BLOCK_FF_QUANTIZE,  // same split, quantizing with the merged amax in bits[0]
    DECODER_BLOCK_FF_QUANTIZE_TOKENS, // complete rows after all tile-local amax values are merged
};

struct decoder_block_ff {
    int phase, tokens;
    float *z;        // tokens * DECODER_BLOCK_FFN values; gate on entry, product on return
    const float *u;  // tokens * DECODER_BLOCK_FFN values
    int16_t *aq;     // tokens * DECODER_BLOCK_FFN values
    float *scale;    // per token, or per part in DECODER_BLOCK_FF_QUANTIZE (all parts write the same value)
    uint32_t *bits;  // amax bits per token or per part; UINT32_MAX marks a non-finite value
#ifdef DECODER_BLOCK_SWIGLU_HVX_ENABLED
    int swiglu_mode;
    float *swiglu_scratch;  // parts * (DECODER_BLOCK_FFN / 2) floats
#endif
#ifdef DECODER_BLOCK_PROFILE
    uint64_t *exp_calls, *exp_skippable;  // parts * DECODER_BLOCK_EXP_KINDS, one row per part
#endif
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
    uint64_t (*swiglu_ticks)[SWIGLU_TICK_COUNT];
#endif
};

#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
struct decoder_block_ffn_tile {
    int tokens, output_offset;
    int swiglu_mode;
    float *gate_tile;
    const float *up_tile;
    float *z;
    uint32_t *amax_bits;
    int *status;
    float *scratch;
    int scratch_stride;
    uint64_t *exp_calls, *exp_skippable;
};

static int decoder_block_scale_ffn_tile(const int64_t *gate_sums, const int64_t *up_sums,
                                        const int32_t *gate_sums32, const int32_t *up_sums32,
                                        const uint8_t *gate_narrow_safe, const uint8_t *up_narrow_safe,
                                        int use_narrow, int tokens, int output_offset,
                                        const float *gate_scale, const float *up_scale,
                                        const float *a_scales, float *gate_tile, float *up_tile) {
    if (!gate_sums || !up_sums || tokens <= 0 || output_offset < 0 ||
        output_offset > DECODER_BLOCK_FFN - 32 || !gate_scale || !up_scale || !a_scales ||
        !gate_tile || !up_tile ||
        (use_narrow && (!gate_sums32 || !up_sums32 || !gate_narrow_safe || !up_narrow_safe)))
        return -1;
    for (int token = 0; token < tokens; ++token) {
        float *gate = gate_tile + (size_t)token * 32;
        float *up = up_tile + (size_t)token * 32;
        int tile_narrow_safe = use_narrow;
        if (tile_narrow_safe)
            for (int i = 0; i < 32; ++i)
                tile_narrow_safe &= gate_narrow_safe[i] && up_narrow_safe[i];
        if (tile_narrow_safe) {
            if (decoder_scale_output_hvx(gate_sums32 + (size_t)token * 32, gate_scale + output_offset,
                                         a_scales[token], 32, gate) ||
                decoder_scale_output_hvx(up_sums32 + (size_t)token * 32, up_scale + output_offset,
                                         a_scales[token], 32, up))
                return 1;
        } else {
            decoder_scale_output(gate_sums + (size_t)token * 32, gate_scale + output_offset,
                                 a_scales[token], 32, gate);
            decoder_scale_output(up_sums + (size_t)token * 32, up_scale + output_offset,
                                 a_scales[token], 32, up);
        }
        for (int i = 0; i < 32; ++i)
            if (!isfinite(gate[i]) || !isfinite(up[i])) return 1;
    }
    return 0;
}

static void decoder_block_ffn_tile_part(const struct decoder_block_ffn_tile *tile, int part, int parts) {
    if (tile && tile->status && part >= 0 && part < parts) tile->status[part] = 0;
    if (!tile || parts <= 0 || part < 0 || part >= parts || tile->tokens <= 0 || tile->tokens % parts ||
        tile->output_offset < 0 ||
        tile->output_offset > DECODER_BLOCK_FFN - 32 || !tile->gate_tile || !tile->up_tile ||
        !tile->z || !tile->amax_bits || !tile->status || !tile->scratch || tile->scratch_stride < 32) {
        if (tile && tile->status && part >= 0 && part < parts) tile->status[part] = 1;
        return;
    }
#ifdef DECODER_BLOCK_PROFILE
    if (!tile->exp_calls || !tile->exp_skippable) {
        tile->status[part] = 1;
        return;
    }
#endif

    const int rows = tile->tokens / parts;
    const int first = part * rows;
    float *gate = tile->gate_tile + (size_t)first * 32;
    const float *up = tile->up_tile + (size_t)first * 32;
    const int values = rows * 32;
#ifdef DECODER_BLOCK_PROFILE
    for (int i = 0; i < values; ++i) {
        const float arg = -gate[i];
        tile->exp_calls[(size_t)part * DECODER_BLOCK_EXP_KINDS + DECODER_BLOCK_EXP_SWIGLU]++;
        if (arg < DECODER_BLOCK_EXP_SKIP_LOW || arg > DECODER_BLOCK_EXP_SKIP_HIGH)
            tile->exp_skippable[(size_t)part * DECODER_BLOCK_EXP_KINDS + DECODER_BLOCK_EXP_SWIGLU]++;
    }
#endif
    if (decoder_block_swiglu_hvx(gate, up, values,
                                 tile->scratch + (size_t)part * tile->scratch_stride,
                                 tile->scratch_stride,
                                 tile->swiglu_mode == DECODER_BLOCK_SWIGLU_RECIP, NULL)) {
        tile->status[part] = 1;
        return;
    }

    for (int row = 0; row < rows; ++row) {
        const int token = first + row;
        float *result = gate + (size_t)row * 32;
        const uint32_t bits = decoder_quant_amax(result, 32);
        if (bits == UINT32_MAX) {
            tile->amax_bits[token] = UINT32_MAX;
            tile->status[part] = 1;
            continue;
        }
        if (tile->amax_bits[token] != UINT32_MAX && bits > tile->amax_bits[token])
            tile->amax_bits[token] = bits;
        memcpy(tile->z + (size_t)token * DECODER_BLOCK_FFN + tile->output_offset,
               result, 32 * sizeof(float));
    }
}
#endif

#ifdef DECODER_BLOCK_PROFILE
#define DECODER_BLOCK_FF_EXP(f, part) \
    (f)->exp_calls + (part) * DECODER_BLOCK_EXP_KINDS, (f)->exp_skippable + (part) * DECODER_BLOCK_EXP_KINDS
#else
#define DECODER_BLOCK_FF_EXP(f, part) NULL, NULL
#endif

static int decoder_block_swiglu(float *z, const float *u, int n, uint64_t *calls, uint64_t *skippable
#ifdef DECODER_BLOCK_SWIGLU_HVX_ENABLED
                                , int mode, float *scratch, uint64_t *ticks
#endif
) {
    (void)calls;
    (void)skippable;
#ifdef DECODER_BLOCK_SWIGLU_HVX_ENABLED
    if (mode != DECODER_BLOCK_SWIGLU_SCALAR) {
#ifdef DECODER_BLOCK_PROFILE
        for (int i = 0; i < n; ++i)
            DECODER_BLOCK_EXP_COUNT(calls, skippable, DECODER_BLOCK_EXP_SWIGLU, -z[i]);
#endif
        return decoder_block_swiglu_hvx(z, u, n, scratch, DECODER_BLOCK_FFN / 2,
                                        mode == DECODER_BLOCK_SWIGLU_RECIP, ticks);
    }
#endif
    for (int i = 0; i < n; ++i) {
#ifdef DECODER_BLOCK_PROFILE
        DECODER_BLOCK_EXP_COUNT(calls, skippable, DECODER_BLOCK_EXP_SWIGLU, -z[i]);
#endif
        z[i] = z[i] / (1.0f + expf(-z[i])) * u[i];
    }
    return 0;
}

#ifdef DECODER_BLOCK_SWIGLU_HVX_ENABLED
#define DECODER_BLOCK_FF_SWIGLU_ARGS(f, part) \
    , (f)->swiglu_mode, (f)->swiglu_scratch + (size_t)(part) * (DECODER_BLOCK_FFN / 2), ticks
#else
#define DECODER_BLOCK_FF_SWIGLU_ARGS(f, part)
#endif

// DECODER_BLOCK_FFN / parts must be a multiple of 32.
static void decoder_block_ff_part(const struct decoder_block_ff *f, int part, int parts) {
    const int n = DECODER_BLOCK_FFN / parts, begin = part * n;
#ifdef DECODER_BLOCK_SWIGLU_HVX_ENABLED
    uint64_t *ticks = NULL;
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
    if (f->swiglu_ticks) ticks = f->swiglu_ticks[part];
#endif
#endif
    if (f->phase == DECODER_BLOCK_FF_TOKENS) {
        for (int t = part; t < f->tokens; t += parts) {
            const size_t at = (size_t)t * DECODER_BLOCK_FFN;
            if (decoder_block_swiglu(f->z + at, f->u + at, DECODER_BLOCK_FFN,
                                     DECODER_BLOCK_FF_EXP(f, part) DECODER_BLOCK_FF_SWIGLU_ARGS(f, part))) {
                f->bits[t] = UINT32_MAX;
                continue;
            }
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
            const uint64_t quant_start = decoder_swiglu_stamp(ticks);
#endif
            f->bits[t] = decoder_quant_amax(f->z + at, DECODER_BLOCK_FFN);
            if (f->bits[t] != UINT32_MAX)
                DECODER_BLOCK_QNT_VALUES(f->z + at, f->bits[t], DECODER_BLOCK_FFN, f->aq + at, &f->scale[t]);
#ifdef DECODER_BLOCK_T512_SWIGLU_AB
            decoder_swiglu_lap(ticks, SWIGLU_QUANT_TICKS, quant_start);
#endif
        }
    } else if (f->phase == DECODER_BLOCK_FF_SWIGLU) {
        if (decoder_block_swiglu(f->z + begin, f->u + begin, n,
                                 DECODER_BLOCK_FF_EXP(f, part) DECODER_BLOCK_FF_SWIGLU_ARGS(f, part)))
            f->bits[part] = UINT32_MAX;
        else
            f->bits[part] = decoder_quant_amax(f->z + begin, n);
    } else if (f->phase == DECODER_BLOCK_FF_QUANTIZE_TOKENS) {
        for (int token = part; token < f->tokens; token += parts) {
            const size_t at = (size_t)token * DECODER_BLOCK_FFN;
            DECODER_BLOCK_QNT_VALUES(f->z + at, f->bits[token], DECODER_BLOCK_FFN,
                                     f->aq + at, &f->scale[token]);
        }
    } else {
        DECODER_BLOCK_QNT_VALUES(f->z + begin, f->bits[0], n, f->aq + begin, &f->scale[part]);
    }
}
#undef DECODER_BLOCK_FF_SWIGLU_ARGS
#endif
