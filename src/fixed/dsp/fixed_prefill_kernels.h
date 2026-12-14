// Exact scalar oracle kernels for the fixed T512 route.
#ifndef DECODER_BLOCK_FIXED_PREFILL_KERNELS_H
#define DECODER_BLOCK_FIXED_PREFILL_KERNELS_H

#include "fixed_kernels.h"

#include <stddef.h>
#include <stdint.h>

int fixed_prefill_encode_rows(const float *input, size_t rows, size_t width,
                              struct fixed_encoding out, uint16_t *codes);
int fixed_prefill_project_codes(const int64_t *sum, const int32_t *row_sum,
                                const float *weight_scale, size_t rows, size_t outputs,
                                struct fixed_encoding in, struct fixed_encoding out,
                                uint16_t *codes);

enum fixed_rope_layout {
    FIXED_ROPE_ROW_MAJOR = 0,
    FIXED_ROPE_HEAD_MAJOR = 1,
};

struct fixed_rope_encodings {
    struct fixed_encoding input, swap, signed_value, cos, sin, by_cos, by_sin, output;
    enum fixed_rope_layout output_layout;
};

int fixed_prefill_rope_rows(const uint16_t *x, size_t rows, size_t heads,
                            const uint16_t *cos, const uint16_t *sin,
                            const float *sign, const struct fixed_rope_encodings *e,
                            uint16_t *output);
int fixed_prefill_narrow_kv_rows(const uint16_t *k, const uint16_t *v, size_t rows,
                                 struct fixed_encoding k16, struct fixed_encoding k8,
                                 struct fixed_encoding v16, struct fixed_encoding v8,
                                 uint8_t *k_codes, uint8_t *v_codes);
int fixed_prefill_silu_table(struct fixed_encoding gate, struct fixed_encoding sigmoid,
                             struct fixed_encoding silu, uint16_t *table, size_t entries);
int fixed_prefill_swiglu_codes(const uint16_t *gate, const uint16_t *up, size_t count,
                               const uint16_t *table, struct fixed_encoding silu,
                               struct fixed_encoding up_encoding, struct fixed_encoding out,
                               uint16_t *product);
/* On Hexagon, all four U16 buffers must be 128-byte aligned for HVX access. */
int fixed_prefill_swiglu_hvx(const uint16_t *gate, const uint16_t *up, size_t count,
                             const uint16_t *table, struct fixed_encoding silu,
                             struct fixed_encoding up_encoding, struct fixed_encoding out,
                             uint16_t *product);

#endif
