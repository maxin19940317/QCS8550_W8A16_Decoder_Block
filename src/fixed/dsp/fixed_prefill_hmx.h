// Fixed-route T512 HMX projections. This interface has no dynamic-route dependency.
#ifndef DECODER_BLOCK_FIXED_PREFILL_HMX_H
#define DECODER_BLOCK_FIXED_PREFILL_HMX_H

#include "fixed_kernels.h"
#include <stddef.h>
#include <stdint.h>

enum { FIXED_PREFILL_ROWS = 64, FIXED_PREFILL_OPS = 7 };
#ifdef DECODER_BLOCK_FIXED_T512_FFN_GROUP
#if DECODER_BLOCK_FIXED_T512_FFN_GROUP != 4 && DECODER_BLOCK_FIXED_T512_FFN_GROUP != 8
#error "fixed T512 FFN group must be 4 or 8 tiles"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_DUMP)
#error "fixed T512 FFN grouping requires a complete prefill call"
#endif
enum { FIXED_PREFILL_FFN_TILES = DECODER_BLOCK_FIXED_T512_FFN_GROUP };
#else
enum { FIXED_PREFILL_FFN_TILES = 1 };
#endif
enum { FIXED_PREFILL_FFN_ROWS = FIXED_PREFILL_ROWS * FIXED_PREFILL_FFN_TILES };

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
#ifdef FIXED_PREFILL_HMX_PLAN_TEST
int fixed_prefill_hmx_vtcm_plan_test(size_t config_bytes, size_t grouped_tiles,
                                     size_t *bytes, size_t *grouped_at, size_t *stride);
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(FIXED_PREFILL_HMX_FAKE)
int fixed_prefill_hmx_fake_projection_packs(void);
#endif
#endif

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
int fixed_prefill_hmx_prepare_destroy(struct fixed_prefill_hmx *h);
int fixed_prefill_hmx_destroy(struct fixed_prefill_hmx *h);
int fixed_prefill_hmx_faulted(const struct fixed_prefill_hmx *h);
int fixed_prefill_hmx_cleanup_pending(const struct fixed_prefill_hmx *h);
size_t fixed_prefill_hmx_vtcm_bytes(const struct fixed_prefill_hmx *h);
// Packs row-major activations and returns sums with output stride `outputs`.
// Grouped FFN projections also accept FIXED_PREFILL_FFN_ROWS.
// only the first `rows` rows are valid.
int fixed_prefill_hmx_project(struct fixed_prefill_hmx *h, int op,
                              const uint16_t *input, size_t rows,
                              const int64_t **sums);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
int fixed_prefill_hmx_projection_begin(struct fixed_prefill_hmx *h);
void fixed_prefill_hmx_projection_end(struct fixed_prefill_hmx *h);
int fixed_prefill_hmx_project_blocks(struct fixed_prefill_hmx *h, int op,
                                     const uint16_t *input, size_t rows,
                                     const int32_t **blocks);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
// Streams INT32 partial columns into `h->sum` and publishes completed column chunks directly.
int fixed_prefill_hmx_project_blocks_stream(struct fixed_prefill_hmx *h, int op,
                                            const uint16_t *input, size_t rows, void *cb_ctx);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
struct fixed_projector;
int fixed_prefill_hmx_pack_activation_parallel(struct fixed_prefill_hmx *h,
                                               struct fixed_projector *pool, int op,
                                               const uint16_t *input, size_t rows);
#endif
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_TILE_FUSE
struct fixed_prefill_project_channel;
struct project_soa;
int fixed_prefill_hmx_project_tile_soa(struct fixed_prefill_hmx *h, int op,
                                       const uint16_t *input, size_t rows,
                                       struct fixed_encoding out,
                                       const struct fixed_prefill_project_channel *channel,
                                       const struct project_soa *soa, uint16_t *codes);
#endif
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
struct fixed_prefill_project_channel;
int fixed_prefill_hmx_project_codes(struct fixed_prefill_hmx *h, int op,
                                    const uint16_t *input, size_t rows,
                                    const struct fixed_prefill_project_channel *channel,
                                    struct fixed_encoding out, uint16_t *codes);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT
uint16_t *fixed_prefill_hmx_swiglu_vtcm(struct fixed_prefill_hmx *h, uint16_t **scratch_out);
#endif
const int32_t *fixed_prefill_hmx_row_sums(const struct fixed_prefill_hmx *h, int op);
int fixed_prefill_hmx_width(const struct fixed_prefill_hmx *h, int op);
int fixed_prefill_hmx_outputs(const struct fixed_prefill_hmx *h, int op);
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
int fixed_prefill_hmx_attention_begin(struct fixed_prefill_hmx *h);
void fixed_prefill_hmx_attention_end(struct fixed_prefill_hmx *h);
#endif
int fixed_prefill_hmx_qk(struct fixed_prefill_hmx *h, const uint16_t *query,
                         size_t rows, size_t first, const uint8_t *key,
                         const int32_t *key_sum, struct fixed_encoding query_encoding,
                         struct fixed_encoding key_encoding, struct fixed_encoding out,
                         uint16_t *score);
#ifdef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
// Internal fused QK+score entry. Under DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT, writes
// directly to caller-private `score` (non-transactional; outer commit owns atomicity) and
// requires `score_table` (65536 entries) to remain immutable for the cache lifetime.
int fixed_prefill_hmx_qk_score(struct fixed_prefill_hmx *h, const uint16_t *query,
                               size_t rows, size_t first, const uint8_t *key,
                               const int32_t *key_sum, struct fixed_encoding query_encoding,
                               struct fixed_encoding key_encoding, struct fixed_encoding out,
                               const uint16_t *score_table, uint16_t *score);
#ifdef DECODER_BLOCK_FIXED_T512_QK_PIPELINE
struct fixed_projector;
int fixed_prefill_hmx_qk_score_pipelined(struct fixed_prefill_hmx *h, struct fixed_projector *pool,
                                         const uint16_t *query, size_t rows, size_t first,
                                         const uint8_t *key, const int32_t *key_sum,
                                         struct fixed_encoding query_encoding,
                                         struct fixed_encoding key_encoding,
                                         struct fixed_encoding out,
                                         const uint16_t *score_table, uint16_t *score);
#ifdef FIXED_PREFILL_QK_FAULT_INJECTION
void fixed_prefill_qk_fault_inject(int producer_head, int producer_tile, int worker_head, int after_all);
#endif
#endif
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT
enum { FIXED_PREFILL_QK_LUT_HALF = 16384, FIXED_PREFILL_QK_LUT_CODES = 2 * FIXED_PREFILL_QK_LUT_HALF };
#ifdef FIXED_PREFILL_QK_LUT_STATS
void fixed_prefill_qk_lut_stats(size_t *hits, size_t *misses);
#endif
#endif
#ifdef DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
#ifdef DECODER_BLOCK_FIXED_T512_AV_LUT_WIDE
enum { FIXED_PREFILL_AV_LUT_HALF = 32768, FIXED_PREFILL_AV_LUT_CODES = 2 * FIXED_PREFILL_AV_LUT_HALF };
#else
enum { FIXED_PREFILL_AV_LUT_HALF = 16384, FIXED_PREFILL_AV_LUT_CODES = 2 * FIXED_PREFILL_AV_LUT_HALF };
#endif
int fixed_prefill_av_lut_build(double multiplier, struct fixed_encoding out,
                               uint16_t *codes, size_t entries);
int fixed_prefill_av_lut_code(const uint16_t *codes, int64_t blocks, double multiplier,
                              struct fixed_encoding out, uint16_t *code);
#ifdef FIXED_PREFILL_AV_LUT_STATS
void fixed_prefill_av_lut_stats_reset(struct fixed_prefill_hmx *h);
void fixed_prefill_av_lut_stats(const struct fixed_prefill_hmx *h,
                                uint64_t *batch_rows, uint64_t *scalar_rows,
                                uint64_t *hits, uint64_t *misses);
#endif
#endif
#ifdef FIXED_PREFILL_QK_STATS
void fixed_prefill_qk_stats_reset(void);
void fixed_prefill_qk_stats(uint64_t *fast, uint64_t *fallback);
void fixed_prefill_qk_range(int64_t *minimum, int64_t *maximum);
#endif
int fixed_prefill_qk_postprocess(const uint16_t *qk, size_t rows, size_t first,
                                 const struct fixed_prefill_qk_postprocess_contract *contract,
                                 uint16_t *score);
#ifdef DECODER_BLOCK_FIXED_T512_SCORE_LUT
int fixed_prefill_qk_score_table(const struct fixed_prefill_qk_postprocess_contract *contract,
                                 uint16_t *table, size_t entries);
int fixed_prefill_qk_score_lookup(const uint16_t *qk, size_t rows, size_t first,
                                  const uint16_t *table, uint16_t *score);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
struct fixed_av_panel;
int fixed_prefill_hmx_av_panel(struct fixed_prefill_hmx *h, const struct fixed_av_panel *panel,
                               const uint8_t *value, struct fixed_encoding probability_encoding,
                               struct fixed_encoding value_encoding, struct fixed_encoding out,
                               uint16_t *attention);
#ifdef FIXED_PREFILL_AV_FAULT_INJECTION
void fixed_prefill_av_fault_inject(int group, int head, int tile);
#endif
#endif
int fixed_prefill_hmx_av(struct fixed_prefill_hmx *h, const uint16_t *probability,
                         size_t rows, size_t first, const uint8_t *value,
                         struct fixed_encoding probability_encoding,
                         struct fixed_encoding value_encoding, struct fixed_encoding out,
                         uint16_t *attention);

#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_VTCM_LUT
uint16_t *fixed_prefill_hmx_softmax_vtcm(struct fixed_prefill_hmx *h, size_t *max_entries_out,
                                         uint16_t **scratch_out);
#endif

#ifdef FIXED_PREFILL_HMX_FAKE
void fixed_prefill_hmx_fake_reset(void);
void fixed_prefill_hmx_fake_fail_after(int allocation);
int fixed_prefill_hmx_fake_live_allocations(void);
int fixed_prefill_hmx_fake_reverse_cleanup_ok(void);
int fixed_prefill_hmx_fake_project_calls(int op);
void fixed_prefill_hmx_fake_stream_fault(int publications, int delay);
#endif

#endif
