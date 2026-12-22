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
    const double *multipliers;  // Optional per-row values of scale * input_scale / output_scale.
    size_t rows, width;
};

struct fixed_projector;

#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
enum fixed_prefill_row_op {
    FIXED_PREFILL_ROWS_REQUANT, FIXED_PREFILL_ROWS_RMS, FIXED_PREFILL_ROWS_ROPE,
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL
    FIXED_PREFILL_ROWS_SWIGLU,
#endif
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
    FIXED_PREFILL_ROWS_ENCODE,
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
    FIXED_PREFILL_ROWS_ACT_PACK,
#endif
#ifdef DECODER_BLOCK_FIXED_T512_COMMIT_OPT
    FIXED_PREFILL_ROWS_COMMIT,
#endif
    FIXED_PREFILL_ROWS_COUNT
};
#ifdef DECODER_BLOCK_FIXED_T512_COMMIT_OPT
int fixed_prefill_commit_part(const void *context, size_t first, size_t length);
#endif
// Each worker owns a non-overlapping row range. Dispatch joins every part before returning.
int fixed_pool_prefill_rows(struct fixed_projector *p, size_t rows, enum fixed_prefill_row_op op,
                            const void *context);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
enum { FIXED_BG_OP_PROJ_PIPE = 0, FIXED_BG_OP_QK_PIPE = 1 };
// Starts background helper workers (parts 1..PARTS-1) asynchronously; caller must join before freeing context.
int fixed_pool_bg_begin(struct fixed_projector *p, int bg_op, const void *context);
int fixed_pool_bg_join(struct fixed_projector *p);
#endif
#endif

static inline void fixed_project_build_multiplier_cache(const float *scales, size_t rows, double input_scale,
                                                        double output_scale, double *multipliers) {
    for (size_t row = 0; row < rows; ++row)
        multipliers[row] = (double)scales[row] * input_scale / output_scale;
}

int fixed_projector_create(struct fixed_projector **out);  // A decoder_block.h status.
// Returns nonzero and leaves the pool alive when a background job is still active.
int fixed_projector_destroy(struct fixed_projector *p);
// Requires the same external owner as dispatch/destroy; this is not a cross-caller lock.
int fixed_projector_busy(const struct fixed_projector *p);
int fixed_projector_cleanup_pending(const struct fixed_projector *p);
#ifdef DECODER_BLOCK_FIXED_HMX_PROJ
int fixed_projector_enable_hmx(struct fixed_projector *p, const struct fixed_projection *weights);
int fixed_projector_hmx_lock(struct fixed_projector *p);
void fixed_projector_hmx_unlock(struct fixed_projector *p);
int fixed_projector_faulted(const struct fixed_projector *p);
#endif
// `rows` must be a multiple of the part count and `width` of 128.
int fixed_project(struct fixed_projector *p, const struct fixed_projection *w, const uint16_t *x,
                  struct fixed_encoding in, struct fixed_encoding out, uint16_t *y);
struct fixed_ffn {
    const uint16_t *gate, *up, *table;
    struct fixed_encoding silu, up_in, out;
    uint16_t *y;  // DECODER_BLOCK_FFN codes
};

// silu_product, split over the same workers. Returns nonzero if a background job is active.
int fixed_pool_swiglu(struct fixed_projector *p, const struct fixed_ffn *f);
// Runs every attention head on the same workers, with the same single-job contract.
int fixed_pool_attend(struct fixed_projector *p, const struct fixed_attention *a);
#ifdef FIXED_PREFILL_SOFTMAX
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
struct fixed_av_panel;
int fixed_pool_prefill_softmax_av_panel(struct fixed_projector *p, const uint16_t *scores,
                                         const uint16_t *table, size_t entries, int allow_hvx,
                                         const struct fixed_av_panel *panel);
#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_VTCM_LUT
int fixed_pool_prefill_softmax_av_panel_vtcm(struct fixed_projector *p, const uint16_t *scores,
                                              const uint16_t *table, size_t entries, int allow_hvx,
                                              const struct fixed_av_panel *panel,
                                              uint16_t *vtcm_scratch);
#endif
#endif
// Dense [14 heads][512 queries][512 codes], with a causal prefix written for each query.
int fixed_pool_prefill_softmax(struct fixed_projector *p, const uint16_t *scores, const uint16_t *table,
                               size_t entries, int allow_hvx, uint16_t *probability);
int fixed_pool_prefill_softmax_tile(struct fixed_projector *p, const uint16_t *scores,
                                    size_t rows, size_t first, const uint16_t *table,
                                    size_t entries, int allow_hvx, uint16_t *probability);
#endif
#endif
