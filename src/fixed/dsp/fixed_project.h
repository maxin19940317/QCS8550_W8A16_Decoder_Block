// One projection of the fixed route, split by output rows into DECODER_BLOCK_FIXED_WORKERS parts. With HVX
// the exact sums come from decoder_linear_dot; the scaling to codes is the same in every build. FIXED_THREADS
// builds run the parts on QuRT workers, other builds run them in order, so the codes do not depend on it.
#ifndef DECODER_BLOCK_FIXED_PROJECT_H
#define DECODER_BLOCK_FIXED_PROJECT_H
#include "fixed_attention.h"
#include "fixed_kernels.h"
#include <stddef.h>
#include <stdint.h>

struct fixed_projection {
    int8_t *codes;      // rows * width, 128-byte aligned
    float *scales;      // rows
    int32_t *row_sums;  // rows: the sum of each weight row
    size_t rows, width;
};

struct fixed_projector;
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
int fixed_prefill_encode_parallel(struct fixed_projector *pool, const float *input, size_t rows,
                                  size_t width, struct fixed_encoding out, uint16_t *codes);
#endif

int fixed_projector_create(struct fixed_projector **out);  // A decoder_block.h status.
void fixed_projector_destroy(struct fixed_projector *p);
// `rows` must be a multiple of the part count and `width` of 128.
void fixed_project(struct fixed_projector *p, const struct fixed_projection *w, const uint16_t *x,
                   struct fixed_encoding in, struct fixed_encoding out, uint16_t *y);
struct fixed_ffn {
    const uint16_t *gate, *up, *table;
    struct fixed_encoding silu, up_in, out;
    uint16_t *y;  // DECODER_BLOCK_FFN codes
};

// silu_product, split over the same workers.
void fixed_pool_swiglu(struct fixed_projector *p, const struct fixed_ffn *f);
// Runs every attention head on the same workers.
void fixed_pool_attend(struct fixed_projector *p, const struct fixed_attention *a);
#ifdef FIXED_PREFILL_SOFTMAX
// Dense [14 heads][512 queries][512 codes], with a causal prefix written for each query.
int fixed_pool_prefill_softmax(struct fixed_projector *p, const uint16_t *scores, const uint16_t *table,
                               size_t entries, int allow_hvx, uint16_t *probability);
int fixed_pool_prefill_softmax_tile(struct fixed_projector *p, const uint16_t *scores,
                                    size_t rows, size_t first, const uint16_t *table,
                                    size_t entries, int allow_hvx, uint16_t *probability);
#endif
#endif
