#ifndef QCS_DECODER_BLOCK_PREFILL_PREPARE_H
#define QCS_DECODER_BLOCK_PREFILL_PREPARE_H
#include "decoder_block.h"
#include "kernels.h"
#include <math.h>

static inline void decoder_block_norm(const float *input, const float *weight, float *out) {
    const int width = DECODER_BLOCK_HIDDEN;
    double ss = 0;
    for (int i = 0; i < width; ++i) ss += (double)input[i] * input[i];
    float inv = 1.0f / sqrtf((float)(ss / width) + 1e-6f);
    for (int i = 0; i < width; ++i) out[i] = input[i] * inv * weight[i];
}

#ifdef DECODER_BLOCK_T512_PREP_WORKERS
// FastRPC promises float alignment; peel the prefix before the first aligned HVX load.
static inline int decoder_block_input_finite_hvx(const float *x, size_t count) {
    while (count && ((uintptr_t)x & 127)) {
        if (!isfinite(*x++)) return 0;
        --count;
    }
    const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1);
    const HVX_Vector exp_mask = Q6_V_vsplat_R(0x7f800000);
    HVX_Vector bad = zero;
    while (count >= 32) {
        const HVX_Vector exponent = Q6_V_vand_VV(*(const HVX_Vector *)x, exp_mask);
        bad = Q6_V_vor_VV(bad, Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(exponent, exp_mask), one, zero));
        x += 32;
        count -= 32;
    }
    uint32_t lanes[32] __attribute__((aligned(128)));
    *(HVX_Vector *)lanes = bad;
    for (int i = 0; i < 32; ++i)
        if (lanes[i]) return 0;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(x[i])) return 0;
    return 1;
}

struct decoder_block_prep {
    int rows, scratch_stride;
    const float *input, *weight;
    float *residual, *scratch, *scale;
    int16_t *aq;
    int *status;
};

static inline void decoder_block_prepare_part(const struct decoder_block_prep *p, int part, int parts) {
    const int width = DECODER_BLOCK_HIDDEN;
    p->status[part] = DECODER_BLOCK_OK;
    for (int t = part; t < p->rows; t += parts) {
        const size_t at = (size_t)t * width;
        const float *x = p->input + at;
        if (p->residual) {
            float *r = p->residual + at;
            for (int i = 0; i < width; ++i) r[i] += x[i];
            x = r;
        }
        float *normalized = p->scratch + (size_t)t * p->scratch_stride;
        decoder_block_norm(x, p->weight, normalized);
        const uint32_t bits = decoder_quant_amax(normalized, width);
        if (bits == UINT32_MAX) {
            p->status[part] = DECODER_BLOCK_BLOCK_NUMERIC;
            return;
        }
        DECODER_BLOCK_QNT_VALUES(normalized, bits, width, p->aq + at, &p->scale[t]);
    }
}

#ifdef DECODER_BLOCK_T512_ROPE_PAR
// Bias, RoPE and the K/V finiteness check of whole rows. Each row is independent and keeps the
// per-element expressions of the serial loop, so the result does not depend on the part count.
struct decoder_block_rope_job {
    int rows;
    float *query, *key, *value;  // [rows][HIDDEN], [rows][KV], [rows][KV]
    const float *bq, *bk, *bv;
    const float *table;          // RoPE table of row 0; one HEAD-wide entry per row
    int *status;
};

static inline void decoder_block_rope_row(float *row, int width, const float *table) {
    const int head = DECODER_BLOCK_HEAD;
    for (int h = 0; h < width; h += head) {
        for (int i = 0; i < head / 2; ++i) {
            const int a = h + i, c = a + head / 2;
            const float x = row[a], y = row[c];
            row[a] = x * table[i] - y * table[i + head / 2];
            row[c] = x * table[i + head / 2] + y * table[i];
        }
    }
}

static inline void decoder_block_rope_part(const struct decoder_block_rope_job *j, int part, int parts) {
    const int hidden = DECODER_BLOCK_HIDDEN, kv = DECODER_BLOCK_KV;
    j->status[part] = DECODER_BLOCK_OK;
    for (int t = part; t < j->rows; t += parts) {
        float *query = j->query + (size_t)t * hidden;
        float *k = j->key + (size_t)t * kv, *v = j->value + (size_t)t * kv;
        for (int n = 0; n < hidden; ++n) query[n] += j->bq[n];
        for (int n = 0; n < kv; ++n) {
            k[n] += j->bk[n];
            v[n] += j->bv[n];
        }
        const float *table = j->table + (size_t)t * DECODER_BLOCK_HEAD;
        decoder_block_rope_row(query, hidden, table);
        decoder_block_rope_row(k, kv, table);
        for (int n = 0; n < kv; ++n)
            if (!isfinite(k[n]) || !isfinite(v[n])) {
                j->status[part] = DECODER_BLOCK_BLOCK_NUMERIC;
                return;
            }
    }
}
#endif
#endif
#endif
