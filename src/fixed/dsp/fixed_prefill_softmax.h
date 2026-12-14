#ifndef DECODER_BLOCK_FIXED_PREFILL_SOFTMAX_H
#define DECODER_BLOCK_FIXED_PREFILL_SOFTMAX_H

#include <stddef.h>
#include <stdint.h>

// T512 candidate: Q15 exponent table and U16 probability encoding (scale 1/65536, offset zero).
// The table includes the first zero, if representable by a uint16 delta. Returns zero on failure.
size_t fixed_prefill_exp_table(double scale, uint16_t *table, size_t capacity);

// The caller supplies the visible prefix only. The output may alias scores.
// allow_hvx selects the same integer normalization in groups of 64 aligned output codes.
int fixed_prefill_softmax(const uint16_t *scores, size_t visible, const uint16_t *table,
                          size_t entries, int allow_hvx, uint16_t *probability);

#endif
