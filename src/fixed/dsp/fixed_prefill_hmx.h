// Fixed-route T512 HMX projections. This interface has no dynamic-route dependency.
#ifndef DECODER_BLOCK_FIXED_PREFILL_HMX_H
#define DECODER_BLOCK_FIXED_PREFILL_HMX_H

#include "fixed_kernels.h"
#include <stddef.h>
#include <stdint.h>

enum { FIXED_PREFILL_ROWS = 64, FIXED_PREFILL_OPS = 7 };
enum fixed_prefill_op {
    FIXED_PREFILL_Q = 0,
    FIXED_PREFILL_K,
    FIXED_PREFILL_V,
    FIXED_PREFILL_O,
    FIXED_PREFILL_GATE,
    FIXED_PREFILL_UP,
    FIXED_PREFILL_DOWN,
};

struct fixed_prefill_hmx;

struct fixed_prefill_qk_postprocess_contract {
    struct fixed_encoding qk;
    struct fixed_encoding attention_scale;
    struct fixed_encoding scaled_qk;
    struct fixed_encoding scaled_qk_nfc;
    struct fixed_encoding mask;
    struct fixed_encoding mask_nfc;
    struct fixed_encoding masked_qk;
    struct fixed_encoding masked_qk_ncf;
    uint16_t attention_scale_code;
};

int fixed_prefill_hmx_create(const int8_t *const weights[FIXED_PREFILL_OPS],
                             const int widths[FIXED_PREFILL_OPS],
                             const int outputs[FIXED_PREFILL_OPS], size_t ops,
                             struct fixed_prefill_hmx **out);
int fixed_prefill_hmx_lock(struct fixed_prefill_hmx *h);
void fixed_prefill_hmx_unlock(struct fixed_prefill_hmx *h);
void fixed_prefill_hmx_destroy(struct fixed_prefill_hmx *h);
int fixed_prefill_hmx_project(struct fixed_prefill_hmx *h, int op,
                              const uint16_t *input, size_t rows,
                              const int64_t **sums);
const int32_t *fixed_prefill_hmx_row_sums(const struct fixed_prefill_hmx *h, int op);
int fixed_prefill_hmx_width(const struct fixed_prefill_hmx *h, int op);
int fixed_prefill_hmx_outputs(const struct fixed_prefill_hmx *h, int op);
int fixed_prefill_hmx_qk(struct fixed_prefill_hmx *h, const uint16_t *query,
                         size_t rows, size_t first, const uint8_t *key,
                         const int32_t *key_sum, struct fixed_encoding query_encoding,
                         struct fixed_encoding key_encoding, struct fixed_encoding out,
                         uint16_t *score);
int fixed_prefill_qk_postprocess(const uint16_t *qk, size_t rows, size_t first,
                                 const struct fixed_prefill_qk_postprocess_contract *contract,
                                 uint16_t *score);
int fixed_prefill_hmx_av(struct fixed_prefill_hmx *h, const uint16_t *probability,
                         size_t rows, size_t first, const uint8_t *value,
                         struct fixed_encoding probability_encoding,
                         struct fixed_encoding value_encoding, struct fixed_encoding out,
                         uint16_t *attention);

#ifdef FIXED_PREFILL_HMX_FAKE
void fixed_prefill_hmx_fake_reset(void);
void fixed_prefill_hmx_fake_fail_after(int allocation);
int fixed_prefill_hmx_fake_live_allocations(void);
int fixed_prefill_hmx_fake_reverse_cleanup_ok(void);
#endif

#endif
