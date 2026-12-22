// Attention of one head of the fixed route. K and V are the converted U8 rows, kept per KV head as
// [capacity][64]; the matrix products give the same codes with and without HVX.
#ifndef DECODER_BLOCK_FIXED_ATTENTION_H
#define DECODER_BLOCK_FIXED_ATTENTION_H
#include "fixed_kernels.h"
#include "fixed_profile.h"
#include "decoder_block.h"
#include <stddef.h>
#include <stdint.h>

struct fixed_attention {
    const uint8_t *k8, *v8;    // [kv_head][capacity][64], 128-byte aligned; capacity is even
    const int32_t *k_sums;     // [kv_head][capacity]: the sum of each converted K row
    size_t capacity, len;      // len counts the current row
    const uint16_t *q;         // q_rope codes of every head
    struct fixed_encoding q_in, k, v, qk, scaled, masked, mask, probabilities, av;
    uint16_t mask_code;
    float scale;
#ifdef DECODER_BLOCK_FIXED_SOFTMAX_LUT
    const uint16_t *softmax_exp_table;
#endif
#ifdef DECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT
    const uint16_t *scale_mask_table;
#endif
    int first;                 // the L0 graph has no mask
    uint16_t *out;             // av codes of every head
    uint16_t *dump_qk, *dump_probabilities;  // Optional [head][len] diagnostic outputs.
};

struct fixed_attention_scratch {
    int16_t q[DECODER_BLOCK_HEAD * 2] __attribute__((aligned(128)));
    uint16_t qk[DECODER_BLOCK_CAPACITY], scaled[DECODER_BLOCK_CAPACITY], masked[DECODER_BLOCK_CAPACITY];
#ifdef DECODER_BLOCK_FIXED_QK_HEADPAIR
    uint16_t qk_pair[DECODER_BLOCK_CAPACITY];
#endif
    uint16_t probabilities[DECODER_BLOCK_CAPACITY];
    float real[DECODER_BLOCK_CAPACITY];
#ifdef DECODER_BLOCK_PROFILE
    uint64_t ticks[FIXED_ATTENTION_TICKS];
#endif
};

void fixed_attend(const struct fixed_attention *a, size_t head, struct fixed_attention_scratch *s);
#ifdef DECODER_BLOCK_FIXED_QK_HEADPAIR
void fixed_attend_pair(const struct fixed_attention *a, size_t first_head, size_t second_head,
                       struct fixed_attention_scratch *s);
#endif
#endif
