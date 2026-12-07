// Attention heads split over the linear workers. Every head runs the same HVX QK, scalar softmax, HVX AV
// and division as the single-thread loop, on its own score buffer, so the result does not depend on the
// number of parts.
#ifndef QCS_DECODER_BLOCK_ATTN_SPLIT_H
#define QCS_DECODER_BLOCK_ATTN_SPLIT_H
#include "attention_hvx.h"
#include "decoder_block.h"
#include <math.h>

enum { DECODER_BLOCK_HEADS = DECODER_BLOCK_HIDDEN / DECODER_BLOCK_HEAD };

struct decoder_block_attn {
    const float *query;                    // DECODER_BLOCK_HIDDEN values, 128-byte aligned
    const float *key, *fresh_key;          // committed rows and rows of the current call
    const float *value, *fresh_value;
    unsigned n_old, n;                     // committed rows and rows this token attends to
    int prefetch;
    float *score;                          // parts * DECODER_BLOCK_CAPACITY values
    float *att;                            // DECODER_BLOCK_HIDDEN values, 128-byte aligned
    int *status;                           // one per part
};

// Part `part` owns heads part, part + parts, ...
static void decoder_block_attn_part(const struct decoder_block_attn *a, int part, int parts) {
    float *score = a->score + (size_t)part * DECODER_BLOCK_CAPACITY;
    a->status[part] = DECODER_BLOCK_OK;
    for (int h = part; h < DECODER_BLOCK_HEADS; h += parts) {
        // The first seven heads share the first KV head, the others the second.
        const unsigned offset = h / 7 * DECODER_BLOCK_HEAD;
        const float max = decoder_block_qk_hvx(a->query + h * DECODER_BLOCK_HEAD, a->key, a->fresh_key,
                                               a->n_old, a->n, offset, score, a->prefetch);
        float sum = 0;
        for (unsigned p = 0; p < a->n; ++p) {
            score[p] = expf(score[p] - max);
            sum += score[p];
        }
        if (sum <= 0 || !isfinite(sum)) {
            a->status[part] = DECODER_BLOCK_BLOCK_NUMERIC;
            return;
        }
        float *att = a->att + h * DECODER_BLOCK_HEAD;
        decoder_block_av_hvx(a->value, a->fresh_value, a->n_old, a->n, offset, score, att, a->prefetch);
        for (int d = 0; d < DECODER_BLOCK_HEAD; ++d) att[d] /= sum;
    }
}
#endif
