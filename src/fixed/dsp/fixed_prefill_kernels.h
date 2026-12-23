// Exact scalar oracle kernels for the fixed T512 route.
#ifndef DECODER_BLOCK_FIXED_PREFILL_KERNELS_H
#define DECODER_BLOCK_FIXED_PREFILL_KERNELS_H

#include "fixed_kernels.h"

#include <stddef.h>
#include <stdint.h>

#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
int fixed_prefill_requant_part(const void *context, size_t first, size_t rows);
int fixed_prefill_rope_part(const void *context, size_t first, size_t rows);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
#ifndef DECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS
#define DECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS 256
#endif
#if DECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS != 128 && \
    DECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS != 256 && \
    DECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS != 512
#error "projection chunk must contain 128, 256 or 512 columns"
#endif
enum { PROJ_PIPE_MAX_CHUNKS = 64,
       PROJ_PIPE_CHUNK_COLS = DECODER_BLOCK_FIXED_T512_PROJ_CHUNK_COLS };
struct proj_pipeline_ctx {
    const int32_t *blocks;
    const struct fixed_prefill_project_channel *channels;
    const struct project_soa *soa;
    struct fixed_encoding out;
    size_t rows, width;
    uint16_t *codes;
    size_t col_begin[PROJ_PIPE_MAX_CHUNKS];
    size_t col_end[PROJ_PIPE_MAX_CHUNKS];
    int ready_chunks;
    int producer_done;
};
int fixed_prefill_proj_pipeline_worker(const void *context, int worker_idx, int worker_count);
int fixed_prefill_proj_pipeline_publish(void *ctx, const int32_t *blocks,
                                        size_t col_begin, size_t col_end);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
int fixed_prefill_hmx_act_pack_part(const void *context, size_t first, size_t rows);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_PIPELINE
int fixed_prefill_qk_pipeline_worker(const void *context, int worker_idx, int worker_count);
#endif
#endif
#endif

struct fixed_prefill_rms_work {
    const uint16_t *x;
    const double *gamma, *bias;
#ifdef DECODER_BLOCK_FIXED_T512_RMS_HVX
    const float *gamma_f, *bias_f;
#endif
    struct fixed_encoding in, out;
    double epsilon;
    uint16_t *y;
};
#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
int fixed_prefill_rms_part(const void *context, size_t first, size_t rows);
#endif

#if defined(DECODER_BLOCK_FIXED_T512_PROJ_INTEGER) || defined(DECODER_BLOCK_FIXED_T512_QK_INTEGER)
static inline int fixed_prefill_integer_requant_product(int64_t blocks, int64_t product,
                                                         int32_t offset, uint16_t *code) {
    const int64_t shifted = product + (INT64_C(128) << 24) + (INT64_C(1) << 23);
    const uint64_t remainder = (uint64_t)shifted & UINT32_MAX;
    const uint64_t error = (uint64_t)(blocks < 0 ? -blocks : blocks) + 4096;
    /* Bound multiplier truncation and both binary64 rounding steps. */
    if (remainder <= error || UINT64_C(0x100000000) - remainder <= error) return 0;
    const int64_t rounded = (shifted >> 32) - offset;
    *code = (uint16_t)(rounded < 0 ? 0 : rounded > 65535 ? 65535 : rounded);
    return 1;
}
static inline int fixed_prefill_integer_requant(int64_t blocks, uint64_t multiplier,
                                                  int32_t offset, uint16_t *code) {
    if (!multiplier || blocks <= -(INT64_C(1) << 22) || blocks >= (INT64_C(1) << 22)) return 0;
    return fixed_prefill_integer_requant_product(blocks, blocks * (int64_t)multiplier, offset, code);
}
#endif

int fixed_prefill_encode_rows(const float *input, size_t rows, size_t width,
                              struct fixed_encoding out, uint16_t *codes);
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
struct fixed_projector;
void fixed_prefill_encode_part(const void *context, size_t first, size_t rows);
int fixed_prefill_check_finite_parallel(struct fixed_projector *pool, const float *input,
                                        size_t rows, size_t width);
int fixed_prefill_encode_parallel_checked(struct fixed_projector *pool, const float *input,
                                          size_t rows, size_t width, struct fixed_encoding out,
                                          uint16_t *codes);
int fixed_prefill_encode_parallel(struct fixed_projector *pool, const float *input, size_t rows,
                                  size_t width, struct fixed_encoding out, uint16_t *codes);
#endif

int fixed_prefill_project_codes(const int64_t *sum, const int32_t *row_sum,
                                const float *weight_scale, size_t rows, size_t outputs,
                                struct fixed_encoding in, struct fixed_encoding out,
                                uint16_t *codes);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE
struct fixed_prefill_project_channel {
    int64_t correction, blocks;
    double multiplier;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_INTEGER
    uint64_t integer_multiplier;
#endif
};
int fixed_prefill_project_prepare(const int32_t *row_sum, const float *weight_scale, size_t outputs,
                                  struct fixed_encoding in, struct fixed_encoding out,
                                  struct fixed_prefill_project_channel *channel);
int fixed_prefill_project_prepared(const int64_t *sum, size_t rows, size_t outputs,
                                   struct fixed_encoding out,
                                   const struct fixed_prefill_project_channel *channel,
                                   uint16_t *stage, size_t stage_count, uint16_t *codes);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
int fixed_prefill_project_blocks_prepared(const int32_t *partial, size_t rows, size_t outputs,
                                          struct fixed_encoding out,
                                          const struct fixed_prefill_project_channel *channel,
                                          uint16_t *stage, size_t stage_count, uint16_t *codes);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
int fixed_prefill_project_code_from_blocks(int32_t partial_blocks,
                                           const struct fixed_prefill_project_channel *channel,
                                           struct fixed_encoding out, uint16_t *code);
#endif
#endif
#ifdef FIXED_PREFILL_PROJECT_STATS
struct project_requant_stats {
    uint64_t total_codes;
    uint64_t vector_blocks;
    uint64_t vector_all_good;
    uint64_t vector_with_fallback;
    uint64_t invalid_lanes;
    uint64_t scalar_executed_lanes;
    uint64_t exact_double_fallbacks;
};
void fixed_prefill_project_stats_reset(void);
void fixed_prefill_project_stats(uint64_t *fast, uint64_t *fallback);
void fixed_prefill_project_requant_stats(struct project_requant_stats *out);
void fixed_prefill_project_stats_record_vector(int all_good, uint64_t invalid_lanes);
#endif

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
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_MAP
int fixed_prefill_rope_map(struct fixed_encoding input, struct fixed_encoding swap,
                           struct fixed_encoding signed_value, uint16_t *map);
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_HVX
int fixed_prefill_rope_map_signs(struct fixed_encoding input, struct fixed_encoding swap,
                                 struct fixed_encoding signed_value,
                                 float sign_low, float sign_high, uint16_t *map);
int fixed_prefill_rope_rows_mapped_signs(const uint16_t *x, size_t rows, size_t heads,
                                         const uint16_t *cos, const uint16_t *sin,
                                         const float *sign, const struct fixed_rope_encodings *e,
                                         const uint16_t *map, float sign_low, float sign_high,
                                         uint16_t *output);
#endif
int fixed_prefill_rope_rows_mapped(const uint16_t *x, size_t rows, size_t heads,
                                   const uint16_t *cos, const uint16_t *sin,
                                   const float *sign, const struct fixed_rope_encodings *e,
                                   const uint16_t *map, uint16_t *output);
#ifdef FIXED_PREFILL_ROPE_STATS
void fixed_prefill_rope_stats_reset(void);
void fixed_prefill_rope_stats(uint64_t *cos_fast, uint64_t *cos_fallback,
                              uint64_t *sin_fast, uint64_t *sin_fallback);
#if defined(DECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER) || defined(DECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER)
int fixed_prefill_rope_test_product(uint16_t left_code, uint16_t right_code,
                                    struct fixed_encoding left, struct fixed_encoding right,
                                    struct fixed_encoding out, uint16_t *result, int *fast);
#endif
#endif
#endif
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
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL
struct fixed_prefill_swiglu_work {
    const uint16_t *gate, *up, *table;
    struct fixed_encoding silu, up_encoding, out;
    uint16_t *product;
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT
    uint16_t *vtcm_scratch;
#endif
};
int fixed_prefill_swiglu_part(const void *context, size_t first, size_t rows, size_t worker_idx);
#endif
#ifdef FIXED_PREFILL_SWIGLU_STATS
void fixed_prefill_swiglu_stats_reset(void);
void fixed_prefill_swiglu_stats(uint64_t *fast, uint64_t *fallback);
#endif

#endif
