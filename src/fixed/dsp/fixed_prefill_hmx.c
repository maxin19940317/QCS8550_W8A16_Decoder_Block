#include "fixed_prefill_hmx.h"
#if defined(DECODER_BLOCK_FIXED_HMX_PROJ) && defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32)
#error "DECODER_BLOCK_FIXED_HMX_PROJ is incompatible with DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) && \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
#error "PROJ_WEIGHT_DMA_SYNC and PROJ_WEIGHT_DMA_ASYNC are mutually exclusive"
#endif
#if (defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
     defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)) && \
    (!defined(DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE) || !defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32))
#error "PROJ_WEIGHT_DMA requires PROJ_PIPELINE and PROJ_BLOCKS32"
#endif
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
#include "fixed_prefill_softmax.h"
#endif
#include "fixed_profile.h"
#if defined(DECODER_BLOCK_FIXED_T512_QK_INTEGER) || defined(DECODER_BLOCK_FIXED_T512_PROJ_DIRECT) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_TILE_FUSE) || defined(DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE)
#include "fixed_prefill_kernels.h"
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_TILE_FUSE
#include "fixed_prefill_soa.h"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_QK_PIPELINE) || defined(DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL)
#include "fixed_project.h"
#endif

#include <limits.h>
#include <math.h>
#include <float.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef DECODER_BLOCK_FIXED_T512_PROJ_COPY_VECTORS
#define DECODER_BLOCK_FIXED_T512_PROJ_COPY_VECTORS 4
#endif
#if DECODER_BLOCK_FIXED_T512_PROJ_COPY_VECTORS != 2 && \
    DECODER_BLOCK_FIXED_T512_PROJ_COPY_VECTORS != 4 && \
    DECODER_BLOCK_FIXED_T512_PROJ_COPY_VECTORS != 8
#error "projection copy batch must contain 2, 4 or 8 vectors"
#endif

enum { TILE = 32, ALIGN = 128, MAX_WIDTH = 4864, MAX_OUTPUTS = 4864 };
enum { ATTENTION_ROWS = 64, ATTENTION_HEADS = 14, ATTENTION_GROUPS = 2,
       ATTENTION_HEAD = 64, ATTENTION_HIDDEN = 896, ATTENTION_KEYS = 512 };
enum { ACT_TILE = FIXED_PREFILL_ROWS * TILE, WEIGHT_TILE = TILE * TILE,
       RESULT_BYTES = FIXED_PREFILL_ROWS * TILE * 4, ACQUIRE_TIMEOUT_US = 100000 };
enum { LO_AT = 0, HI_AT = LO_AT + MAX_WIDTH / TILE * ACT_TILE,
       WEIGHT_AT = HI_AT + MAX_WIDTH / TILE * ACT_TILE,
       RESULT_AT = WEIGHT_AT + MAX_WIDTH / TILE * WEIGHT_TILE,
       CONFIG_AT = RESULT_AT + 2 * RESULT_BYTES };
#ifdef FIXED_PREFILL_HMX_PROBE_CROP
static const int required_widths[FIXED_PREFILL_OPS] = {128, 128, 128, 128, 128, 128, 128};
static const int required_outputs[FIXED_PREFILL_OPS] = {32, 32, 32, 32, 32, 32, 32};
#else
static const int required_widths[FIXED_PREFILL_OPS] = {896, 896, 896, 896, 896, 896, 4864};
static const int required_outputs[FIXED_PREFILL_OPS] = {896, 128, 128, 896, 4864, 4864, 896};
#endif

static int valid_projection_rows(int op, size_t rows) {
    return (rows > 0 && rows <= FIXED_PREFILL_ROWS) ||
           (op >= FIXED_PREFILL_GATE && rows == FIXED_PREFILL_FFN_ROWS);
}

#if defined(DECODER_BLOCK_FIXED_T512_PROJ_DIRECT) || defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32)
static int project_blocks32_bound(int width, uint64_t *bound) {
    if (width <= 0 || !bound || (uint64_t)width > UINT64_MAX / (128u * 255u)) return 0;
    // Each signed INT8-by-U8 plane is bounded by width*128*255; shifting the low plane
    // by eight and adding the high plane still fits INT32 for the supported widths.
    const uint64_t plane_bound = (uint64_t)width * 128u * 255u;
    const uint64_t shifted_bound = plane_bound + (plane_bound + 255u) / 256u;
    if (plane_bound > INT32_MAX || shifted_bound > INT32_MAX) return 0;
    *bound = shifted_bound;
    return 1;
}
#endif

static int multiply_size(size_t a, size_t b, size_t *result) {
    if (!result || (a && b > SIZE_MAX / a)) return -1;
    *result = a * b;
    return 0;
}

#if !defined(FIXED_PREFILL_HMX_FAKE) || defined(FIXED_PREFILL_HMX_PLAN_TEST)
struct fixed_hmx_vtcm_plan {
    size_t config_at, grouped_at, grouped_stride, grouped_tiles, bytes;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_QKVO_VTCM
    size_t qkvo_at[4];
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC
    size_t weight_slot1_at;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT
    size_t swiglu_lut_at;
    size_t swiglu_scratch_at;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_VTCM_LUT
    size_t softmax_lut_at;
    size_t softmax_scratch_at;
    size_t softmax_max_entries;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_VTCM_LUT
    size_t qk_lut_at;
    size_t qk_scratch_at;
#endif
};

static int align_size(size_t value, size_t alignment, size_t *result) {
    if (!result || !alignment || (alignment & (alignment - 1)) ||
        value > SIZE_MAX - (alignment - 1)) return -1;
    *result = (value + alignment - 1) & ~(alignment - 1);
    return 0;
}

static int plan_hmx_vtcm(size_t config_bytes, size_t grouped_tiles,
                         struct fixed_hmx_vtcm_plan *plan) {
    if (!plan || !grouped_tiles || config_bytes > SIZE_MAX - CONFIG_AT) return -1;
    const size_t base = CONFIG_AT + config_bytes;
    size_t grouped_at = base, additional;
    const size_t stride = 2 * (size_t)HI_AT;
    if (grouped_tiles > 1 && align_size(base, ACT_TILE, &grouped_at)) return -1;
    if (grouped_tiles - 1 > SIZE_MAX / stride) return -1;
    additional = (grouped_tiles - 1) * stride;
    if (grouped_at > SIZE_MAX - additional || grouped_at + additional > UINT32_MAX) return -1;
    size_t total = grouped_at + additional;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_QKVO_VTCM
    if (align_size(total, ACT_TILE, &total)) return -1;
    for (int op = FIXED_PREFILL_Q; op <= FIXED_PREFILL_O; ++op) {
        size_t op_bytes;
        if (multiply_size((size_t)required_widths[op], (size_t)required_outputs[op], &op_bytes))
            return -1;
        if (total > SIZE_MAX - op_bytes || total + op_bytes > UINT32_MAX) return -1;
        plan->qkvo_at[op] = total;
        total += op_bytes;
    }
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC
    const size_t slot1_bytes = (size_t)(MAX_WIDTH / TILE) * WEIGHT_TILE;
    if (align_size(total, ACT_TILE, &total)) return -1;
    if (total > SIZE_MAX - slot1_bytes || total + slot1_bytes > UINT32_MAX) return -1;
    plan->weight_slot1_at = total;
    total += slot1_bytes;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT
    const size_t swiglu_lut_bytes = (size_t)65536 * sizeof(uint16_t);
    const size_t swiglu_scratch_bytes = (size_t)4 * 128;
    if (align_size(total, 128, &total)) return -1;
    if (total > SIZE_MAX - (swiglu_lut_bytes + swiglu_scratch_bytes) ||
        total + swiglu_lut_bytes + swiglu_scratch_bytes > UINT32_MAX) return -1;
    plan->swiglu_lut_at = total;
    total += swiglu_lut_bytes;
    plan->swiglu_scratch_at = total;
    total += swiglu_scratch_bytes;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_VTCM_LUT
    const size_t softmax_max_entries = 16384u;
    const size_t softmax_lut_bytes = softmax_max_entries * sizeof(uint16_t);
    const size_t softmax_scratch_bytes = (size_t)4 * 128;
    if (align_size(total, 128, &total)) return -1;
    if (total > SIZE_MAX - (softmax_lut_bytes + softmax_scratch_bytes) ||
        total + softmax_lut_bytes + softmax_scratch_bytes > UINT32_MAX) return -1;
    plan->softmax_lut_at = total;
    plan->softmax_max_entries = softmax_max_entries;
    total += softmax_lut_bytes;
    plan->softmax_scratch_at = total;
    total += softmax_scratch_bytes;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_VTCM_LUT
    const size_t qk_lut_bytes = (size_t)32768 * sizeof(uint16_t);
    const size_t qk_scratch_bytes = (size_t)4 * 128;
    if (align_size(total, 128, &total)) return -1;
    if (total > SIZE_MAX - (qk_lut_bytes + qk_scratch_bytes) ||
        total + qk_lut_bytes + qk_scratch_bytes > UINT32_MAX) return -1;
    plan->qk_lut_at = total;
    total += qk_lut_bytes;
    plan->qk_scratch_at = total;
    total += qk_scratch_bytes;
#endif
    plan->config_at = CONFIG_AT;
    plan->grouped_at = grouped_at;
    plan->grouped_stride = stride;
    plan->grouped_tiles = grouped_tiles;
    plan->bytes = total;
    return 0;
}

#ifdef FIXED_PREFILL_HMX_PLAN_TEST
int fixed_prefill_hmx_vtcm_plan_test(size_t config_bytes, size_t grouped_tiles,
                                     size_t *bytes, size_t *grouped_at, size_t *stride) {
    struct fixed_hmx_vtcm_plan plan;
    if (plan_hmx_vtcm(config_bytes, grouped_tiles, &plan) || !bytes || !grouped_at || !stride)
        return -1;
    *bytes = plan.bytes;
    *grouped_at = plan.grouped_at;
    *stride = plan.grouped_stride;
    return 0;
}
#endif
#endif

static int valid_shape(const int *widths, const int *outputs, size_t ops) {
    if (!widths || !outputs || ops != FIXED_PREFILL_OPS) return 0;
    for (size_t i = 0; i < ops; ++i)
        if (widths[i] != required_widths[i] || outputs[i] != required_outputs[i] ||
            widths[i] <= 0 || outputs[i] <= 0 || widths[i] % 128 || outputs[i] % TILE)
            return 0;
    return 1;
}

static int valid_encoding(struct fixed_encoding e) {
    return isfinite(e.scale) && e.scale > 0;
}

static uint16_t requantize(double real, struct fixed_encoding out) {
    const double code = floor(real / out.scale - out.offset + 0.5);
    return (uint16_t)(code < 0 ? 0 : code > UINT16_MAX ? UINT16_MAX : code);
}

static int mix_add_parameters(struct fixed_encoding ea, struct fixed_encoding eb,
                              struct fixed_encoding out, int64_t *ia, int64_t *ib,
                              int *shift) {
    const double ma = ea.scale / out.scale, mb = eb.scale / out.scale;
    if (!isfinite(ma) || !isfinite(mb) || ma <= 0 || mb <= 0 || !ia || !ib || !shift) return -1;
    int exponent = 0;
    frexp(ma > mb ? ma : mb, &exponent);
    *shift = 15 - exponent;
    if (*shift <= 0 || *shift >= 63) return -1;
    const double da = floor(ldexp(ma, *shift) + 0.5);
    const double db = floor(ldexp(mb, *shift) + 0.5);
    if (!isfinite(da) || !isfinite(db) || da < 0 || db < 0 ||
        da >= 0x1p63 || db >= 0x1p63) return -1;
    *ia = (int64_t)da;
    *ib = (int64_t)db;
    const int64_t max_a = llabs((int64_t)ea.offset) > llabs((int64_t)UINT16_MAX + ea.offset)
                              ? llabs((int64_t)ea.offset)
                              : llabs((int64_t)UINT16_MAX + ea.offset);
    const int64_t max_b = llabs((int64_t)eb.offset) > llabs((int64_t)UINT16_MAX + eb.offset)
                              ? llabs((int64_t)eb.offset)
                              : llabs((int64_t)UINT16_MAX + eb.offset);
    if ((*ia && max_a > INT64_MAX / *ia) || (*ib && max_b > INT64_MAX / *ib)) return -1;
    const int64_t bound_a = max_a * *ia, bound_b = max_b * *ib;
    return bound_a > INT64_MAX - bound_b ? -1 : 0;
}

static uint16_t mix_add_code(uint16_t a, struct fixed_encoding ea, int64_t ia,
                             uint16_t b, struct fixed_encoding eb, int64_t ib,
                             int shift, struct fixed_encoding out) {
    const int64_t sum = ((int64_t)a + ea.offset) * ia + ((int64_t)b + eb.offset) * ib;
    const int64_t mixed = (sum + ((int64_t)1 << (shift - 1))) >> shift;
    const int64_t code = mixed - out.offset;
    return (uint16_t)(code < 0 ? 0 : code > UINT16_MAX ? UINT16_MAX : code);
}

#if defined(DECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT) && !defined(DECODER_BLOCK_FIXED_T512_QK_INTEGER)
#error "QK block lookup requires integer QK"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT) && !defined(DECODER_BLOCK_FIXED_T512)
#error "AV block lookup requires fixed T512"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_AV_LUT_WIDE) && !defined(DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT)
#error "wide AV lookup requires the fixed T512 AV block lookup"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_AV_ZP0) && \
    (!defined(DECODER_BLOCK_FIXED_T512_AV_PREFIX) || !defined(DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT))
#error "AV zero-offset specialization requires prefix and block lookup"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_DIRECT) && \
    (!defined(DECODER_BLOCK_FIXED_T512_PROJ_CACHED) || !defined(DECODER_BLOCK_FIXED_T512))
#error "direct projection requantization requires cached fixed T512 projection"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && \
    (!defined(DECODER_BLOCK_FIXED_T512_PROJ_CACHED) || defined(DECODER_BLOCK_FIXED_T512_PROJ_DIRECT) || \
     defined(DECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE))
#error "INT32 projection blocks require cached non-direct projection"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_QK_VTCM_LUT) && \
    (!defined(DECODER_BLOCK_FIXED_T512_QK_PIPELINE) || !defined(DECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT) || \
     !defined(DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE))
#error "QK VTCM LUT requires QK_PIPELINE, QK_BLOCK_LUT and QK_SCORE_FUSE"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_AV_ROW64_OPT) && \
    (!defined(DECODER_BLOCK_FIXED_T512_AV_EPILOGUE_HVX) || !defined(DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT) || \
     !defined(DECODER_BLOCK_FIXED_T512_AV_ZP0) || !defined(DECODER_BLOCK_FIXED_T512_AV_PREFIX))
#error "AV_ROW64_OPT requires AV_EPILOGUE_HVX, AV_BLOCK_LUT, AV_ZP0 and AV_PREFIX"
#endif

enum fixed_hmx_lifecycle {
    FIXED_HMX_BUILDING = 1,
    FIXED_HMX_READY = 2,
    FIXED_HMX_CLEANUP_PENDING = 3,
};

static uint16_t attention_blocks_code(int64_t blocks, double multiplier, struct fixed_encoding out) {
    const double value = (double)(blocks * 256) * multiplier;
    const double code = floor(floor(value * 256 + 0.5) / 256 + 0.5) - out.offset;
    return (uint16_t)(code < 0 ? 0 : code > UINT16_MAX ? UINT16_MAX : code);
}

static uint16_t attention_product_code(int64_t product, int64_t weight_sum,
                                       int32_t input_offset, double multiplier,
                                       struct fixed_encoding out) {
    const int64_t blocks = (product >> 8) + ((weight_sum * input_offset + 127) >> 8);
    return attention_blocks_code(blocks, multiplier, out);
}

#ifdef DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
int fixed_prefill_av_lut_build(double multiplier, struct fixed_encoding out,
                               uint16_t *codes, size_t entries) {
    if (!codes || entries != FIXED_PREFILL_AV_LUT_CODES || !isfinite(multiplier) || multiplier <= 0.0)
        return -1;
    for (int32_t block = -FIXED_PREFILL_AV_LUT_HALF; block < FIXED_PREFILL_AV_LUT_HALF; ++block)
        codes[block + FIXED_PREFILL_AV_LUT_HALF] = attention_blocks_code(block, multiplier, out);
    return 0;
}

int fixed_prefill_av_lut_code(const uint16_t *codes, int64_t blocks, double multiplier,
                              struct fixed_encoding out, uint16_t *code) {
    if (!codes || !code || !isfinite(multiplier) || multiplier <= 0.0 ||
        blocks > INT64_MAX / 256 || blocks < INT64_MIN / 256)
        return -1;
    if (blocks >= -FIXED_PREFILL_AV_LUT_HALF && blocks < FIXED_PREFILL_AV_LUT_HALF) {
        *code = codes[blocks + FIXED_PREFILL_AV_LUT_HALF];
        return 1;
    }
    *code = attention_blocks_code(blocks, multiplier, out);
    return 0;
}
#endif

#ifdef DECODER_BLOCK_FIXED_T512_QK_INTEGER
#ifdef FIXED_PREFILL_QK_STATS
static uint64_t qk_fast_count, qk_fallback_count;
static int64_t qk_min_blocks, qk_max_blocks;
void fixed_prefill_qk_stats_reset(void) {
    qk_fast_count = qk_fallback_count = 0;
    qk_min_blocks = INT64_MAX;
    qk_max_blocks = INT64_MIN;
}
void fixed_prefill_qk_stats(uint64_t *fast, uint64_t *fallback) {
    *fast = qk_fast_count;
    *fallback = qk_fallback_count;
}
void fixed_prefill_qk_range(int64_t *minimum, int64_t *maximum) {
    *minimum = qk_min_blocks;
    *maximum = qk_max_blocks;
}
#endif

static uint16_t qk_product_code(int64_t product, int64_t correction_blocks,
                                double multiplier, uint64_t integer_multiplier,
                                struct fixed_encoding out) {
    const int64_t blocks = (product >> 8) + correction_blocks;
#ifdef FIXED_PREFILL_QK_STATS
    if (blocks < qk_min_blocks) qk_min_blocks = blocks;
    if (blocks > qk_max_blocks) qk_max_blocks = blocks;
#endif
    uint16_t code;
    if (fixed_prefill_integer_requant(blocks, integer_multiplier, out.offset, &code)) {
#ifdef FIXED_PREFILL_QK_STATS
        ++qk_fast_count;
#endif
        return code;
    }
#ifdef FIXED_PREFILL_QK_STATS
    ++qk_fallback_count;
#endif
    return attention_blocks_code(blocks, multiplier, out);
}
#endif

#ifdef DECODER_BLOCK_FIXED_T512_AV_PREFIX
static void value_prefix(const uint8_t *value, size_t first, uint32_t *prefix) {
    for (size_t group = 0; group < ATTENTION_GROUPS; ++group) {
        uint32_t sum[ATTENTION_HEAD] = {0};
        for (size_t col = 0; col < first; ++col)
            for (size_t d = 0; d < ATTENTION_HEAD; ++d)
                sum[d] += value[(col * ATTENTION_GROUPS + group) * ATTENTION_HEAD + d];
        for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
            for (size_t d = 0; d < ATTENTION_HEAD; ++d) {
                sum[d] += value[((first + row) * ATTENTION_GROUPS + group) * ATTENTION_HEAD + d];
                prefix[(group * ATTENTION_ROWS + row) * ATTENTION_HEAD + d] = sum[d];
            }
        }
    }
}
#endif
#ifdef FIXED_PREFILL_HMX_FAKE

struct fake_op {
    int width, outputs;
    size_t nonzero;
    size_t *offsets;
    int32_t *indices;
    int8_t *values;
    int32_t *row_sums;
};

#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
enum fixed_hmx_dma_state {
    FIXED_HMX_DMA_IDLE = 0,
    FIXED_HMX_DMA_INFLIGHT = 1,
    FIXED_HMX_DMA_FAILED_UNDRAINED = 2,
};
#endif

struct fixed_prefill_hmx {
    struct fake_op op[FIXED_PREFILL_OPS];
    int64_t *sum;
    int locked;
    enum fixed_hmx_lifecycle lifecycle;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    const uint16_t *projection_activation;
    int projection_width;
    size_t projection_rows;
    int projection_reuse;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
    int projection_prepacked;
#endif
#endif
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    int panel_active;
    size_t qk_next, av_next;
#endif
};

enum { FAKE_MAX_ALLOCATIONS = 2 + 4 * FIXED_PREFILL_OPS };
static int fake_live, fake_calls, fake_failure = -1, fake_reverse_ok = 1;
static int fake_project_calls[FIXED_PREFILL_OPS];
static int fake_stream_fail_after = -1, fake_stream_delay;
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(FIXED_PREFILL_HMX_PLAN_TEST)
static int fake_projection_packs;
#endif
static void *fake_allocations[FAKE_MAX_ALLOCATIONS];

void fixed_prefill_hmx_fake_reset(void) {
    if (fake_live) {
        fake_reverse_ok = 0;
        return;
    }
    fake_calls = 0;
    fake_failure = -1;
    fake_reverse_ok = 1;
    fake_stream_fail_after = -1;
    fake_stream_delay = 0;
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(FIXED_PREFILL_HMX_PLAN_TEST)
    fake_projection_packs = 0;
#endif
    memset(fake_project_calls, 0, sizeof(fake_project_calls));
}

void fixed_prefill_hmx_fake_fail_after(int allocation) { fake_failure = allocation; }
int fixed_prefill_hmx_fake_live_allocations(void) { return fake_live; }
int fixed_prefill_hmx_fake_reverse_cleanup_ok(void) { return fake_reverse_ok; }
int fixed_prefill_hmx_fake_project_calls(int op) {
    return op >= 0 && op < FIXED_PREFILL_OPS ? fake_project_calls[op] : -1;
}
void fixed_prefill_hmx_fake_stream_fault(int publications, int delay) {
    fake_stream_fail_after = publications;
    fake_stream_delay = delay < 0 ? 0 : delay;
}
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(FIXED_PREFILL_HMX_PLAN_TEST)
int fixed_prefill_hmx_fake_projection_packs(void) { return fake_projection_packs; }
#endif

static void *allocate(size_t bytes) {
    if (fake_failure >= 0 && fake_calls++ == fake_failure) return NULL;
    void *p = calloc(1, bytes);
    if (p) {
        if (fake_live >= FAKE_MAX_ALLOCATIONS) {
            free(p);
            return NULL;
        }
        fake_allocations[fake_live++] = p;
    }
    return p;
}

static void release(void *p) {
    if (!p) return;
    if (!fake_live || fake_allocations[fake_live - 1] != p) fake_reverse_ok = 0;
    else --fake_live;
    free(p);
}

static int prepare_fake(struct fake_op *op, const int8_t *weights, int width, int outputs) {
    size_t entries;
    if (!weights || multiply_size((size_t)width, (size_t)outputs, &entries)) return -1;
    size_t nonzero = 0;
    for (size_t i = 0; i < entries; ++i) nonzero += weights[i] != 0;
    size_t offset_bytes, index_bytes;
    if (multiply_size((size_t)outputs + 1, sizeof(*op->offsets), &offset_bytes) ||
        multiply_size(nonzero, sizeof(*op->indices), &index_bytes)) return -1;
    op->offsets = allocate(offset_bytes);
    op->indices = allocate(index_bytes ? index_bytes : 1);
    op->values = allocate(nonzero ? nonzero : 1);
    op->row_sums = allocate((size_t)outputs * sizeof(*op->row_sums));
    if (!op->offsets || !op->indices || !op->values || !op->row_sums) return -1;
    op->width = width;
    op->outputs = outputs;
    op->nonzero = nonzero;
    size_t at = 0;
    for (int n = 0; n < outputs; ++n) {
        op->offsets[n] = at;
        int32_t row_sum = 0;
        for (int k = 0; k < width; ++k) {
            const int8_t value = weights[(size_t)n * width + k];
            row_sum += value;
            if (value) {
                op->indices[at] = k;
                op->values[at++] = value;
            }
        }
        op->row_sums[n] = row_sum;
    }
    op->offsets[outputs] = at;
    return at == nonzero ? 0 : -1;
}

int fixed_prefill_hmx_prepare_destroy(struct fixed_prefill_hmx *h) {
    (void)h;
    return 0;
}

int fixed_prefill_hmx_faulted(const struct fixed_prefill_hmx *h) {
    return h && h->lifecycle == FIXED_HMX_CLEANUP_PENDING;
}

int fixed_prefill_hmx_cleanup_pending(const struct fixed_prefill_hmx *h) {
    return h && h->lifecycle == FIXED_HMX_CLEANUP_PENDING;
}

size_t fixed_prefill_hmx_vtcm_bytes(const struct fixed_prefill_hmx *h) {
    (void)h;
    return 0;
}

int fixed_prefill_hmx_destroy(struct fixed_prefill_hmx *h) {
    if (!h) return 0;
    h->lifecycle = FIXED_HMX_CLEANUP_PENDING;
    h->locked = 0;
    for (int i = FIXED_PREFILL_OPS - 1; i >= 0; --i) {
        release(h->op[i].row_sums);
        release(h->op[i].values);
        release(h->op[i].indices);
        release(h->op[i].offsets);
    }
    release(h->sum);
    release(h);
    return 0;
}

int fixed_prefill_hmx_create(const int8_t *const weights[FIXED_PREFILL_OPS],
                             const int widths[FIXED_PREFILL_OPS],
                             const int outputs[FIXED_PREFILL_OPS], size_t ops,
                             struct fixed_prefill_hmx **out) {
    if (!out) return -1;
    *out = NULL;
    if (!weights || !valid_shape(widths, outputs, ops)) return -1;
    for (size_t i = 0; i < ops; ++i) if (!weights[i]) return -1;
    size_t sum_count, sum_bytes;
    if (multiply_size(FIXED_PREFILL_FFN_ROWS, MAX_OUTPUTS, &sum_count) ||
        multiply_size(sum_count, sizeof(int64_t), &sum_bytes)) return -1;
    struct fixed_prefill_hmx *h = allocate(sizeof(*h));
    if (!h) return -1;
    h->lifecycle = FIXED_HMX_BUILDING;
    h->sum = allocate(sum_bytes);
    if (!h->sum) goto failed;
    for (size_t i = 0; i < ops; ++i)
        if (prepare_fake(&h->op[i], weights[i], widths[i], outputs[i])) goto failed;
    h->lifecycle = FIXED_HMX_READY;
    *out = h;
    return 0;
failed:
    if (fixed_prefill_hmx_destroy(h)) {
#ifndef FIXED_PREFILL_HMX_MUTATION_DROP_FAILED_CREATE_OWNER
        h->lifecycle = FIXED_HMX_CLEANUP_PENDING;
        *out = h;
#endif
    }
    return -1;
}

int fixed_prefill_hmx_lock(struct fixed_prefill_hmx *h) {
    if (!h || h->lifecycle != FIXED_HMX_READY || h->locked) return -1;
    h->locked = 1;
    return 0;
}

void fixed_prefill_hmx_unlock(struct fixed_prefill_hmx *h) {
    if (h) {
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
        fixed_prefill_hmx_projection_end(h);
#endif
        h->locked = 0;
    }
}

static int fake_hmx_project_raw(struct fixed_prefill_hmx *h, int op,
                                const uint16_t *input, size_t rows,
                                const int64_t **sums) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !h->locked || op < 0 || op >= FIXED_PREFILL_OPS ||
        !input || !sums || !valid_projection_rows(op, rows) || ((uintptr_t)input & (ALIGN - 1))) return -1;
    ++fake_project_calls[op];
    const struct fake_op *p = &h->op[op];
    for (size_t row = 0; row < rows; ++row)
        for (int n = 0; n < p->outputs; ++n) {
            int64_t value = 0;
            for (size_t i = p->offsets[n]; i < p->offsets[n + 1]; ++i) {
                const uint16_t code = input[row * (size_t)p->width + p->indices[i]];
                const uint8_t low = (uint8_t)code, high = (uint8_t)(code >> 8);
#ifdef FIXED_PREFILL_HMX_SWAP_PLANES
                value += (int64_t)p->values[i] * high + 256 * (int64_t)p->values[i] * low;
#else
                value += (int64_t)p->values[i] * low + 256 * (int64_t)p->values[i] * high;
#endif
            }
            h->sum[row * (size_t)p->outputs + n] = value;
        }
    *sums = h->sum;
    return 0;
}

int fixed_prefill_hmx_project(struct fixed_prefill_hmx *h, int op,
                              const uint16_t *input, size_t rows,
                              const int64_t **sums) {
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    (void)h;
    (void)op;
    (void)input;
    (void)rows;
    (void)sums;
    return -1;
#else
    return fake_hmx_project_raw(h, op, input, rows, sums);
#endif
}

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
int fixed_prefill_hmx_projection_begin(struct fixed_prefill_hmx *h) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !h->locked || h->projection_reuse) return -1;
    h->projection_rows = 0;
    h->projection_reuse = 1;
    return 0;
}

void fixed_prefill_hmx_projection_end(struct fixed_prefill_hmx *h) {
    if (h) {
        h->projection_rows = 0;
        h->projection_reuse = 0;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
        h->projection_prepacked = 0;
#endif
    }
}

static int project_blocks32(const int64_t *sum, size_t count, int32_t *blocks) {
    for (size_t i = 0; i < count; ++i) {
        const int64_t value = sum[i] >> 8;
        if (value < INT32_MIN || value > INT32_MAX) return -1;
        blocks[i] = (int32_t)value;
    }
    return 0;
}

int fixed_prefill_hmx_project_blocks(struct fixed_prefill_hmx *h, int op,
                                     const uint16_t *input, size_t rows,
                                     const int32_t **blocks) {
    uint64_t bound;
    if (op >= 0 && op < FIXED_PREFILL_OPS &&
        !project_blocks32_bound(h ? h->op[op].width : 0, &bound)) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
    const int64_t *sum = NULL;
    if (!blocks || fake_hmx_project_raw(h, op, input, rows, &sum)) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
    const size_t count = rows * (size_t)h->op[op].outputs;
    int32_t *target = (int32_t *)h->sum;
    if (project_blocks32(sum, count, target)) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
#if defined(FIXED_PREFILL_HMX_PLAN_TEST)
    if (!h->projection_reuse || h->projection_activation != input || h->projection_width != h->op[op].width ||
        h->projection_rows != rows) {
        ++fake_projection_packs;
        if (h->projection_reuse) {
            h->projection_activation = input;
            h->projection_width = h->op[op].width;
            h->projection_rows = rows;
        }
    }
#endif
    *blocks = target;
    return 0;
}
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
int fixed_prefill_hmx_act_pack_part(const void *context, size_t first, size_t rows) {
    (void)context; (void)first; (void)rows;
    return 0;
}
int fixed_prefill_hmx_pack_activation_parallel(struct fixed_prefill_hmx *h,
                                               struct fixed_projector *pool, int op,
                                               const uint16_t *input, size_t rows) {
    (void)h; (void)pool; (void)op; (void)input; (void)rows;
    return 0;
}
#endif
int fixed_prefill_hmx_project_blocks_stream(struct fixed_prefill_hmx *h, int op,
                                            const uint16_t *input, size_t rows, void *cb_ctx) {
    const int32_t *blocks = NULL;
    if (fixed_prefill_hmx_project_blocks(h, op, input, rows, &blocks)) return -1;
    const size_t outputs = (size_t)h->op[op].outputs;
    int published = 0;
    for (size_t begin = 0; cb_ctx && begin < outputs; begin += PROJ_PIPE_CHUNK_COLS) {
        if (fake_stream_fail_after == published) return -1;
        for (volatile int spin = 0; spin < fake_stream_delay; ++spin) {}
        const size_t end = begin + PROJ_PIPE_CHUNK_COLS < outputs ? begin + PROJ_PIPE_CHUNK_COLS : outputs;
        if (fixed_prefill_proj_pipeline_publish(cb_ctx, blocks, begin, end)) return -1;
        ++published;
    }
    return cb_ctx && fake_stream_fail_after == published ? -1 : 0;
}
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_TILE_FUSE
int fixed_prefill_hmx_project_tile_soa(struct fixed_prefill_hmx *h, int op,
                                       const uint16_t *input, size_t rows,
                                       struct fixed_encoding out,
                                       const struct fixed_prefill_project_channel *channel,
                                       const struct project_soa *soa, uint16_t *codes) {
    const int32_t *blocks = NULL;
    if (!soa || !codes || fixed_prefill_hmx_project_blocks(h, op, input, rows, &blocks)) return -1;
    const size_t outputs = (size_t)h->op[op].outputs;
    uint16_t *stage = malloc(rows * outputs * sizeof(*stage));
    if (!stage) return -1;
    const int rc = fixed_prefill_project_blocks_prepared(blocks, rows, outputs, out, channel,
                                                         stage, rows * outputs, codes);
    free(stage);
    return rc;
}
#endif
#endif

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
int fixed_prefill_hmx_project_codes(struct fixed_prefill_hmx *h, int op,
                                    const uint16_t *input, size_t rows,
                                    const struct fixed_prefill_project_channel *channel,
                                    struct fixed_encoding out, uint16_t *codes) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !h->locked || op < 0 || op >= FIXED_PREFILL_OPS ||
        !input || !channel || !codes || !valid_projection_rows(op, rows) || ((uintptr_t)input & (ALIGN - 1)) ||
        !isfinite(out.scale) || out.scale <= 0.0 || out.offset > 0 || out.offset < -65535) return -1;
    uint64_t bound;
    if (!project_blocks32_bound(h->op[op].width, &bound)) return -1;
    (void)bound;
    for (int col = 0; col < h->op[op].outputs; ++col)
        if (!isfinite(channel[col].multiplier) || channel[col].multiplier <= 0.0) return -1;
    const int64_t *sums = NULL;
    if (fixed_prefill_hmx_project(h, op, input, rows, &sums)) return -1;
    const size_t outputs = (size_t)h->op[op].outputs;
    for (size_t row = 0; row < rows; ++row)
        for (size_t col = 0; col < outputs; ++col) {
            const int64_t shifted = sums[row * outputs + col] >> 8;
            if (shifted < INT32_MIN || shifted > INT32_MAX ||
                fixed_prefill_project_code_from_blocks((int32_t)shifted, channel + col,
                                                       out, codes + row * outputs + col)) return -1;
        }
    return 0;
}
#endif

static int qk_backend(struct fixed_prefill_hmx *h, const uint16_t *query,
                      size_t first, const uint8_t *key, const int32_t *key_sum,
                      struct fixed_encoding qe, struct fixed_encoding ke,
                      struct fixed_encoding out, const uint16_t *score_table, uint16_t *stage) {
    (void)h;
#ifndef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
    (void)score_table;
#endif
    const double multiplier = qe.scale * ke.scale / out.scale;
#ifdef DECODER_BLOCK_FIXED_T512_QK_INTEGER
    const int eligible = ke.offset >= -255 && ke.offset <= 0 && isfinite(multiplier) &&
                         multiplier > 0.0 && multiplier <= 1.0;
    const uint64_t integer_multiplier = eligible ? (uint64_t)floor(multiplier * 0x1p40) : 0;
#endif
    for (size_t head = 0; head < ATTENTION_HEADS; ++head) {
#ifdef FIXED_PREFILL_ATTENTION_LAYOUT_MUTATION
        const size_t group = (head / 7) ^ 1u;
#else
        const size_t group = head / 7;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_INTEGER
        int64_t corrections[ATTENTION_KEYS];
        if (eligible)
            for (size_t col = 0; col < first + ATTENTION_ROWS; ++col) {
                const int64_t sum = key_sum[col * ATTENTION_GROUPS + group] +
                                    (int64_t)ATTENTION_HEAD * ke.offset;
                corrections[col] = (sum * qe.offset + 127) >> 8;
            }
#endif
        for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
            const uint16_t *q = query + row * ATTENTION_HIDDEN + head * ATTENTION_HEAD;
            int64_t q_total = 0;
            for (size_t d = 0; d < ATTENTION_HEAD; ++d) q_total += q[d];
            const size_t visible = first + row + 1;
            for (size_t col = 0; col < visible; ++col) {
                int64_t product = 0;
                for (size_t d = 0; d < ATTENTION_HEAD; ++d)
                    product += (int64_t)key[col * ATTENTION_GROUPS * ATTENTION_HEAD +
                                           group * ATTENTION_HEAD + d] * q[d];
#ifndef FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION
                product += (int64_t)ke.offset * q_total;
#endif
                const int64_t sum = key_sum[col * ATTENTION_GROUPS + group] +
                                    (int64_t)ATTENTION_HEAD * ke.offset;
#ifdef DECODER_BLOCK_FIXED_T512_QK_INTEGER
                if (eligible) {
                    uint16_t code = qk_product_code(product, corrections[col], multiplier, integer_multiplier, out);
#ifdef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
                    if (score_table) code = score_table[code];
#endif
                    stage[(head * ATTENTION_ROWS + row) * ATTENTION_KEYS + col] = code;
                    continue;
                }
#ifdef FIXED_PREFILL_QK_STATS
                ++qk_fallback_count;
#endif
#endif
                {
                    uint16_t code = attention_product_code(product, sum, qe.offset, multiplier, out);
#ifdef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
                    if (score_table) code = score_table[code];
#endif
                    stage[(head * ATTENTION_ROWS + row) * ATTENTION_KEYS + col] = code;
                }
            }
        }
    }
    return 0;
}

static int av_backend(struct fixed_prefill_hmx *h, const uint16_t *probability,
                      size_t first, const uint8_t *value, struct fixed_encoding pe,
                      struct fixed_encoding ve, struct fixed_encoding out,
                      uint16_t *stage
#ifdef DECODER_BLOCK_FIXED_T512_AV_PREFIX
                      , const uint32_t *prefix
#endif
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
                      , const struct fixed_av_panel *panel
#endif
                      ) {
    (void)h;
    const double multiplier = pe.scale * ve.scale / out.scale;
    for (size_t head = 0; head < ATTENTION_HEADS; ++head) {
#ifdef FIXED_PREFILL_ATTENTION_LAYOUT_MUTATION
        const size_t group = (head / 7) ^ 1u;
#else
        const size_t group = head / 7;
#endif
        for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
            const size_t visible = first + row + 1;
            const uint16_t *p = probability ? probability + (head * ATTENTION_ROWS + row) * ATTENTION_KEYS : NULL;
            int64_t p_total = 0;
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
            const size_t plane_bytes = (first + ATTENTION_ROWS) * ATTENTION_ROWS;
            const uint8_t *low = panel ? panel->bytes + 2 * head * plane_bytes : NULL;
            const uint8_t *high = low ? low + plane_bytes : NULL;
            if (panel) p_total = panel->sums[head * ATTENTION_ROWS + row];
            else
#endif
                for (size_t col = 0; col < visible; ++col) p_total += p[col];
            for (size_t d = 0; d < ATTENTION_HEAD; ++d) {
                int64_t product = 0, column = 0;
                for (size_t col = 0; col < visible; ++col) {
                    const uint8_t v = value[col * ATTENTION_GROUPS * ATTENTION_HEAD +
                                            group * ATTENTION_HEAD + d];
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
                    if (panel) {
                        const size_t offset = fixed_av_panel_row_offset(row, col) + col % FIXED_AV_PANEL_COLS;
                        product += (int64_t)v * (low[offset] + 256 * high[offset]);
                    } else
#endif
                        product += (int64_t)v * p[col];
#ifndef DECODER_BLOCK_FIXED_T512_AV_PREFIX
                    column += v;
#endif
                }
#ifdef DECODER_BLOCK_FIXED_T512_AV_PREFIX
#ifdef DECODER_BLOCK_FIXED_T512_AV_ZP0
                if (pe.offset != 0)
#endif
                column = prefix[(group * ATTENTION_ROWS + row) * ATTENTION_HEAD + d];
#endif
#ifndef FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION
                product += (int64_t)ve.offset * p_total;
#endif
                const int64_t sum = column + (int64_t)visible * ve.offset;
                stage[row * ATTENTION_HIDDEN + head * ATTENTION_HEAD + d] =
                    attention_product_code(product, sum, pe.offset, multiplier, out);
            }
        }
    }
    return 0;
}

#else

#include <HAP_compute_res.h>
#include <HAP_power.h>
#include <hexagon_types.h>
#include <hexkl_micro.h>
#include <hvx_hexagon_protos.h>
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
#include <hexagon_protos.h>
#include <qurt_memory.h>
#endif

struct fixed_hmx_op {
    uint8_t *tiles;
    int32_t *row_sums;
    int width, outputs;
};

#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
enum fixed_hmx_dma_state {
    FIXED_HMX_DMA_IDLE = 0,
    FIXED_HMX_DMA_INFLIGHT = 1,
    FIXED_HMX_DMA_FAILED_UNDRAINED = 2,
};
#endif

struct fixed_prefill_hmx {
    unsigned context;
    uint8_t *vtcm;
    int powered, locked;
    enum fixed_hmx_lifecycle lifecycle;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    const uint16_t *projection_activation;
    int projection_width;
    size_t projection_rows;
    int projection_reuse;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
    int projection_prepacked;
#endif
#endif
#ifdef DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
    uint16_t av_codes[FIXED_PREFILL_AV_LUT_CODES];
    double av_multiplier;
    int32_t av_offset;
#ifdef FIXED_PREFILL_AV_LUT_STATS
    uint64_t av_batch_rows, av_scalar_rows, av_lut_hits, av_lut_misses;
#endif
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT
    uint16_t qk_codes[FIXED_PREFILL_QK_LUT_CODES];
    double qk_multiplier;
    int32_t qk_offset;
#ifdef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
    const uint16_t *qk_score_table;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_VTCM_LUT
    int qk_vtcm_ready;
#endif
#endif
    struct fixed_hmx_op op[FIXED_PREFILL_OPS];
    struct fixed_hmx_vtcm_plan vtcm_plan;
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
    uint8_t *dma_desc;
    enum fixed_hmx_dma_state dma_state;
#endif
    int64_t *sum;
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    uint8_t *key_panels, *value_panels;
    int panel_active;
    size_t qk_next, av_next;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
    int8_t *qk_matrix;
    uint8_t *qk_packed;
    uint16_t *qk_qrows;
    uint16_t *av_stage;
    int8_t *av_matrix;
    uint8_t *av_packed;
    int64_t av_p_total[ATTENTION_ROWS];
#ifdef DECODER_BLOCK_FIXED_T512_QK_PIPELINE
    int32_t *qk_blocks;
    struct {
        const struct fixed_prefill_hmx *h;
        size_t first, outputs;
        double multiplier;
        uint64_t integer_multiplier;
        struct fixed_encoding out;
        const uint16_t *score_table;
        uint16_t *score;
        int32_t col_fix[ATTENTION_KEYS] __attribute__((aligned(128)));
        int ready_heads;
        int producer_done;
    } qk_pipe;
#endif
#endif
};

static int power(void *context, int on) {
    HAP_power_request_t request;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_HMX;
    request.hmx.power_up = on;
    return HAP_power_set(context, &request);
}

static void *aligned_allocate(size_t alignment, size_t bytes) {
    if (!bytes || bytes > SIZE_MAX - alignment) return NULL;
    return memalign(alignment, bytes);
}

static int prepare(struct fixed_hmx_op *op, const int8_t *weights, int width, int outputs) {
    size_t tile_bytes, row_sum_bytes, column_bytes;
    if (!weights || multiply_size((size_t)width, (size_t)outputs, &tile_bytes) ||
        multiply_size((size_t)outputs, sizeof(*op->row_sums), &row_sum_bytes) ||
        multiply_size((size_t)width, TILE, &column_bytes)) return -1;
    op->width = width;
    op->outputs = outputs;
    op->tiles = aligned_allocate(2048, tile_bytes);
    op->row_sums = aligned_allocate(ALIGN, row_sum_bytes);
    int8_t *column = aligned_allocate(ALIGN, column_bytes);
    if (!op->tiles || !op->row_sums || !column) { free(column); return -1; }
    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    int rc = 0;
    for (int c = 0; !rc && c < outputs / TILE; ++c) {
        for (int n = 0; n < TILE; ++n) {
            const int8_t *row = weights + (size_t)(c * TILE + n) * width;
            int32_t sum = 0;
            for (int k = 0; k < width; ++k) {
                column[(size_t)k * TILE + n] = row[k];
                sum += row[k];
            }
            op->row_sums[c * TILE + n] = sum;
        }
        for (int g = 0; !rc && g < width / TILE; ++g)
            rc = hexkl_micro_hmx_rm_to_wh_i8(op->tiles, (size_t)c * chunk + (size_t)g * WEIGHT_TILE,
                                              column, g, 0, TILE);
    }
    free(column);
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
    if (!rc && qurt_mem_cache_clean((qurt_addr_t)op->tiles, tile_bytes,
                                    QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE))
        rc = -1;
#endif
    return rc;
}

int fixed_prefill_hmx_faulted(const struct fixed_prefill_hmx *h) {
    if (!h) return 0;
    if (h->lifecycle == FIXED_HMX_CLEANUP_PENDING) return 1;
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
    if (h->dma_state == FIXED_HMX_DMA_FAILED_UNDRAINED) return 1;
#endif
    return 0;
}

int fixed_prefill_hmx_cleanup_pending(const struct fixed_prefill_hmx *h) {
    return h && h->lifecycle == FIXED_HMX_CLEANUP_PENDING;
}

size_t fixed_prefill_hmx_vtcm_bytes(const struct fixed_prefill_hmx *h) {
    return h ? h->vtcm_plan.bytes : 0;
}

// Preflight teardown quiescence check (R11-P1-01): attempts bounded drain/poll without freeing any
// resources or losing the sole owner `h`. Returns 0 only when DM0 is proven IDLE.
int fixed_prefill_hmx_prepare_destroy(struct fixed_prefill_hmx *h) {
    if (!h) return 0;
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
    if (h->dma_state == FIXED_HMX_DMA_INFLIGHT) {
        const uint32_t st = (uint32_t)Q6_R_dmwait();
        __asm__ volatile("" ::: "memory");
        h->dma_state = (st == HEXAGON_UDMA_DM0_STATUS_IDLE)
                           ? FIXED_HMX_DMA_IDLE
                           : FIXED_HMX_DMA_FAILED_UNDRAINED;
    } else if (h->dma_state == FIXED_HMX_DMA_FAILED_UNDRAINED) {
        const uint32_t st = (uint32_t)Q6_R_dmpoll();
        __asm__ volatile("" ::: "memory");
        if (st == HEXAGON_UDMA_DM0_STATUS_IDLE) h->dma_state = FIXED_HMX_DMA_IDLE;
    }
    return h->dma_state == FIXED_HMX_DMA_IDLE ? 0 : -1;
#else
    return 0;
#endif
}

// Return-valued destructor (R11-P1-01): refuses to unlock HMX, release compute resources, free any
// child buffer, or free the sole owner `h` unless DM0 quiescence is proven.
int fixed_prefill_hmx_destroy(struct fixed_prefill_hmx *h) {
    if (!h) return 0;
    h->lifecycle = FIXED_HMX_CLEANUP_PENDING;
#ifndef FIXED_PREFILL_DMA_MUTATION_FREE_UNDRAINED_OWNER
    if (fixed_prefill_hmx_prepare_destroy(h)) return -1;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    fixed_prefill_hmx_projection_end(h);
#endif
    if (h->locked && h->context) {
        if (HAP_compute_res_hmx_unlock(h->context)) return -1;
        h->locked = 0;
    }
    if (h->context) {
        if (HAP_compute_res_release(h->context)) return -1;
        h->context = 0;
        h->vtcm = NULL;
    }
    if (h->powered) {
#ifdef FIXED_PREFILL_HMX_MUTATION_IGNORE_POWER_OFF
        power(h, 0);
#else
        if (power(h, 0)) return -1;
#endif
        h->powered = 0;
    }
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
    free(h->dma_desc);
    h->dma_desc = NULL;
#endif
    for (int i = FIXED_PREFILL_OPS - 1; i >= 0; --i) {
        free(h->op[i].row_sums);
        h->op[i].row_sums = NULL;
        free(h->op[i].tiles);
        h->op[i].tiles = NULL;
    }
#ifdef DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
#ifdef DECODER_BLOCK_FIXED_T512_QK_PIPELINE
    free(h->qk_blocks);
    h->qk_blocks = NULL;
#endif
    free(h->av_packed);
    h->av_packed = NULL;
    free(h->av_matrix);
    h->av_matrix = NULL;
    free(h->av_stage);
    h->av_stage = NULL;
    free(h->qk_qrows);
    h->qk_qrows = NULL;
    free(h->qk_packed);
    h->qk_packed = NULL;
    free(h->qk_matrix);
    h->qk_matrix = NULL;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    free(h->value_panels);
    h->value_panels = NULL;
    free(h->key_panels);
    h->key_panels = NULL;
#endif
    free(h->sum);
    h->sum = NULL;
    free(h);
    return 0;
}

int fixed_prefill_hmx_create(const int8_t *const weights[FIXED_PREFILL_OPS],
                             const int widths[FIXED_PREFILL_OPS],
                             const int outputs[FIXED_PREFILL_OPS], size_t ops,
                             struct fixed_prefill_hmx **out) {
    if (!out) return -1;
    *out = NULL;
    if (!weights || !valid_shape(widths, outputs, ops)) return -1;
    for (size_t i = 0; i < ops; ++i) if (!weights[i]) return -1;
#ifndef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
    size_t sum_count, sum_bytes;
    if (multiply_size(FIXED_PREFILL_FFN_ROWS, MAX_OUTPUTS, &sum_count) ||
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
        multiply_size(sum_count, sizeof(int32_t), &sum_bytes)) return -1;
#else
        multiply_size(sum_count, sizeof(int64_t), &sum_bytes)) return -1;
#endif
#endif
    struct fixed_prefill_hmx *h = calloc(1, sizeof(*h));
    if (!h) return -1;
    h->lifecycle = FIXED_HMX_BUILDING;
#ifndef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
    h->sum = aligned_allocate(ALIGN, sum_bytes);
    if (!h->sum) goto failed;
#else
    for (size_t i = 0; i < ops; ++i) {
        uint64_t bound;
        if (!project_blocks32_bound(widths[i], &bound)) goto failed;
    }
#endif
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    const size_t panel_bytes = (size_t)ATTENTION_GROUPS * ATTENTION_KEYS * ATTENTION_HEAD;
    h->key_panels = aligned_allocate(2048, panel_bytes);
    h->value_panels = aligned_allocate(2048, panel_bytes);
    if (!h->key_panels || !h->value_panels) goto failed;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
    h->qk_matrix = aligned_allocate(ALIGN, (size_t)ATTENTION_HEAD * ATTENTION_KEYS);
    h->qk_packed = aligned_allocate(2048, (size_t)ATTENTION_HEAD * ATTENTION_KEYS);
    h->qk_qrows = aligned_allocate(ALIGN, (size_t)ATTENTION_ROWS * ATTENTION_HEAD * sizeof(uint16_t));
    h->av_stage = aligned_allocate(ALIGN, (size_t)ATTENTION_ROWS * ATTENTION_HIDDEN * sizeof(uint16_t));
    h->av_matrix = aligned_allocate(ALIGN, (size_t)ATTENTION_KEYS * ATTENTION_HEAD);
    h->av_packed = aligned_allocate(2048, (size_t)ATTENTION_KEYS * ATTENTION_HEAD);
    if (!h->qk_matrix || !h->qk_packed || !h->qk_qrows ||
        !h->av_stage || !h->av_matrix || !h->av_packed) goto failed;
#ifdef DECODER_BLOCK_FIXED_T512_QK_PIPELINE
    h->qk_blocks = aligned_allocate(ALIGN, (size_t)ATTENTION_HEADS * ATTENTION_ROWS * ATTENTION_KEYS * sizeof(int32_t));
    if (!h->qk_blocks) goto failed;
#endif
#endif
    for (size_t i = 0; i < ops; ++i)
        if (prepare(&h->op[i], weights[i], widths[i], outputs[i])) goto failed;
    if (power(h, 1)) goto failed;
    h->powered = 1;
    const size_t config = hexkl_micro_hmx_config_size();
    size_t grouped_tiles = 1;
#ifdef DECODER_BLOCK_FIXED_T512_FFN_GROUP
    grouped_tiles = FIXED_PREFILL_FFN_TILES;
#endif
    if (plan_hmx_vtcm(config, grouped_tiles, &h->vtcm_plan)) goto failed;
    compute_res_attr_t attr;
    if (HAP_compute_res_attr_init(&attr) ||
        HAP_compute_res_attr_set_vtcm_param(&attr, (uint32_t)h->vtcm_plan.bytes, 1) ||
        HAP_compute_res_attr_set_hmx_param(&attr, 1)) goto failed;
    h->context = HAP_compute_res_acquire(&attr, ACQUIRE_TIMEOUT_US);
    if (!h->context) goto failed;
    h->vtcm = HAP_compute_res_attr_get_vtcm_ptr(&attr);
    if (!h->vtcm) goto failed;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_QKVO_VTCM
    for (int op = FIXED_PREFILL_Q; op <= FIXED_PREFILL_O; ++op) {
        const size_t bytes = (size_t)h->op[op].width * (size_t)h->op[op].outputs;
        memcpy(h->vtcm + h->vtcm_plan.qkvo_at[op], h->op[op].tiles, bytes);
    }
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
    /* V73 hardware rule (verified on QCS8550 unsigned PD): DM0 descriptors must reside
     * in 32B-aligned L2-cached heap/DDR, never in VTCM. */
    h->dma_desc = aligned_allocate(64, 2 * 64);
    if (!h->dma_desc) goto failed;
    memset(h->dma_desc, 0, 2 * 64);
#endif
    h->lifecycle = FIXED_HMX_READY;
    *out = h;
    return 0;
failed:
    if (fixed_prefill_hmx_destroy(h)) {
#ifndef FIXED_PREFILL_HMX_MUTATION_DROP_FAILED_CREATE_OWNER
        h->lifecycle = FIXED_HMX_CLEANUP_PENDING;
        *out = h;
#endif
    }
    return -1;
}

int fixed_prefill_hmx_lock(struct fixed_prefill_hmx *h) {
    if (!h || h->lifecycle != FIXED_HMX_READY || h->locked || !h->context || !h->vtcm) return -1;
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
    if (h->dma_state != FIXED_HMX_DMA_IDLE) return -1;
#endif
    if (HAP_compute_res_hmx_lock(h->context)) return -1;
    h->locked = 1;
    if (hexkl_micro_hmx_setup_acc_read_int32(h->vtcm, h->vtcm_plan.config_at)) {
#ifdef FIXED_PREFILL_HMX_MUTATION_IGNORE_ROLLBACK_UNLOCK
        (void)HAP_compute_res_hmx_unlock(h->context);
        h->locked = 0;
#else
        if (HAP_compute_res_hmx_unlock(h->context) == 0) {
            h->locked = 0;
        } else {
            h->lifecycle = FIXED_HMX_CLEANUP_PENDING;
        }
#endif
        return -1;
    }
    return 0;
}

void fixed_prefill_hmx_unlock(struct fixed_prefill_hmx *h) {
    if (!h || !h->locked) return;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    fixed_prefill_hmx_projection_end(h);
#endif
    if (!HAP_compute_res_hmx_unlock(h->context)) {
        h->locked = 0;
    } else {
        h->lifecycle = FIXED_HMX_CLEANUP_PENDING;
    }
}

static void store_rows(uint8_t *to, const HVX_Vector v[4]) {
    const HVX_VectorPair ab = Q6_W_vshuff_VVR(v[1], v[0], 32);
    const HVX_VectorPair cd = Q6_W_vshuff_VVR(v[3], v[2], 32);
    const HVX_VectorPair even = Q6_W_vshuff_VVR(Q6_V_lo_W(cd), Q6_V_lo_W(ab), 64);
    const HVX_VectorPair odd = Q6_W_vshuff_VVR(Q6_V_hi_W(cd), Q6_V_hi_W(ab), 64);
    *(HVX_Vector *)to = Q6_V_lo_W(even);
    *(HVX_Vector *)(to + ACT_TILE) = Q6_V_lo_W(odd);
    *(HVX_Vector *)(to + 2 * ACT_TILE) = Q6_V_hi_W(even);
    *(HVX_Vector *)(to + 3 * ACT_TILE) = Q6_V_hi_W(odd);
}

static void load_activation_rows(uint8_t *vtcm, const uint16_t *input, int width,
                                 size_t total_rows, size_t first_row, size_t count_rows) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x00ff00ff);
    const HVX_Vector zero = Q6_V_vsplat_R(0);
    // Unpacked HMX rows are not merged or returned, so leave their VTCM slots untouched.
    const int begin = (int)first_row;
    const int end = (int)((first_row + count_rows + 3) & ~(size_t)3);
    for (int row = begin; row < end; row += 4)
        for (int block = 0; block < width / 128; ++block) {
            HVX_Vector lo[4], hi[4];
            for (int lane = 0; lane < 4; ++lane) {
                if ((size_t)(row + lane) < total_rows) {
                    const HVX_Vector *v = (const HVX_Vector *)(input + (size_t)(row + lane) * width) + 2 * block;
                    lo[lane] = Q6_Vub_vpack_VhVh_sat(Q6_V_vand_VV(v[1], mask), Q6_V_vand_VV(v[0], mask));
                    hi[lane] = Q6_Vub_vpack_VhVh_sat(Q6_Vuh_vlsr_VuhR(v[1], 8),
                                                      Q6_Vuh_vlsr_VuhR(v[0], 8));
                } else {
                    lo[lane] = zero;
                    hi[lane] = zero;
                }
            }
            const int at = 4 * block * ACT_TILE + row * TILE;
            store_rows(vtcm + LO_AT + at, lo);
            store_rows(vtcm + HI_AT + at, hi);
        }
}

static void load_activation(uint8_t *vtcm, const uint16_t *input, int width, size_t rows) {
    load_activation_rows(vtcm, input, width, rows, 0, rows);
}

static void merge_row(const HVX_Vector *low, const HVX_Vector *high, int64_t *sum) {
    const HVX_Vector lo = *low, hi = *high;
#ifdef FIXED_PREFILL_HMX_SWAP_PLANES
    const HVX_Vector shifted = Q6_Vw_vasl_VwR(lo, 8);
    const HVX_Vector value = Q6_Vw_vadd_VwVw(hi, shifted);
    HVX_Vector top = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(hi, 31), Q6_Vw_vasr_VwR(lo, 24));
#else
    const HVX_Vector shifted = Q6_Vw_vasl_VwR(hi, 8);
    const HVX_Vector value = Q6_Vw_vadd_VwVw(lo, shifted);
    HVX_Vector top = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(lo, 31), Q6_Vw_vasr_VwR(hi, 24));
#endif
    top = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VuwVuw(shifted, value), top, Q6_V_vsplat_R(1));
    const HVX_VectorPair pair = Q6_W_vshuff_VVR(top, value, -4);
    ((HVX_Vector *)sum)[0] = Q6_V_lo_W(pair);
    ((HVX_Vector *)sum)[1] = Q6_V_hi_W(pair);
}

int fixed_prefill_hmx_project(struct fixed_prefill_hmx *h, int op,
                              const uint16_t *input, size_t rows,
                              const int64_t **sums) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !h->locked || !h->sum || op < 0 || op >= FIXED_PREFILL_OPS ||
        !input || !sums || !valid_projection_rows(op, rows) || ((uintptr_t)input & (ALIGN - 1))) return -1;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    (void)input;
    (void)rows;
    (void)sums;
    return -1;
#endif
    const int width = h->op[op].width, outputs = h->op[op].outputs;
    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    size_t activation[FIXED_PREFILL_FFN_TILES] = {0};
    size_t tiles = 1, rows_per_tile = rows;
#ifdef DECODER_BLOCK_FIXED_T512_FFN_GROUP
    if (rows > FIXED_PREFILL_ROWS) {
        tiles = FIXED_PREFILL_FFN_TILES;
        rows_per_tile = FIXED_PREFILL_ROWS;
        for (size_t tile = 1; tile < tiles; ++tile)
            activation[tile] = h->vtcm_plan.grouped_at +
                               (tile - 1) * h->vtcm_plan.grouped_stride;
    }
#endif
    for (size_t tile = 0; tile < tiles; ++tile)
        load_activation(h->vtcm + activation[tile], input + tile * rows_per_tile * width,
                        width, rows_per_tile);
    for (int tile = 0; tile < outputs / TILE; ++tile) {
        const uint8_t *weights = h->op[op].tiles + (size_t)tile * chunk;
        for (size_t i = 0; i < chunk / sizeof(HVX_Vector); ++i)
            ((HVX_Vector *)(h->vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
        for (size_t block = 0; block < tiles; ++block) {
            for (int plane = 0; plane < 2; ++plane) {
                const int offset = (int)activation[block] + (plane ? HI_AT : LO_AT);
                hexkl_micro_hmx_acc_clear_int32();
                for (int k = 0; k < width / TILE; ++k)
                    if (hexkl_micro_hmx_mm_u8i8(h->vtcm, offset + k * ACT_TILE,
                                                WEIGHT_AT + k * WEIGHT_TILE)) return -1;
                if (hexkl_micro_hmx_acc_read_int32(h->vtcm, CONFIG_AT,
                                                   RESULT_AT + plane * RESULT_BYTES)) return -1;
            }
            for (size_t row = 0; row < rows_per_tile; ++row)
                merge_row((const HVX_Vector *)(h->vtcm + RESULT_AT) + row,
                          (const HVX_Vector *)(h->vtcm + RESULT_AT + RESULT_BYTES) + row,
                          h->sum + (block * rows_per_tile + row) * outputs + tile * TILE);
        }
    }
    *sums = h->sum;
    return 0;
}

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
int fixed_prefill_hmx_projection_begin(struct fixed_prefill_hmx *h) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !h->locked || h->projection_reuse) return -1;
    h->projection_rows = 0;
    h->projection_reuse = 1;
    return 0;
}

void fixed_prefill_hmx_projection_end(struct fixed_prefill_hmx *h) {
    if (h) {
        h->projection_rows = 0;
        h->projection_reuse = 0;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
        h->projection_prepacked = 0;
#endif
    }
}

static void merge_row_blocks(const HVX_Vector *low, const HVX_Vector *high, int32_t *sum) {
#ifdef FIXED_PREFILL_HMX_SWAP_PLANES
    *(HVX_Vector *)sum = Q6_Vw_vadd_VwVw(*low, Q6_Vw_vasr_VwR(*high, 8));
#else
    *(HVX_Vector *)sum = Q6_Vw_vadd_VwVw(*high, Q6_Vw_vasr_VwR(*low, 8));
#endif
}

int fixed_prefill_hmx_project_blocks(struct fixed_prefill_hmx *h, int op,
                                     const uint16_t *input, size_t rows,
                                     const int32_t **blocks) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !h->locked || op < 0 || op >= FIXED_PREFILL_OPS || !input || !blocks ||
        !valid_projection_rows(op, rows) || ((uintptr_t)input & (ALIGN - 1))) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
    uint64_t bound;
    if (!project_blocks32_bound(h->op[op].width, &bound)) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
    const int width = h->op[op].width, outputs = h->op[op].outputs;
    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    size_t activation[FIXED_PREFILL_FFN_TILES] = {0};
    size_t tiles = 1, rows_per_tile = rows;
#ifdef DECODER_BLOCK_FIXED_T512_FFN_GROUP
    if (rows > FIXED_PREFILL_ROWS) {
        tiles = FIXED_PREFILL_FFN_TILES;
        rows_per_tile = FIXED_PREFILL_ROWS;
        for (size_t tile = 1; tile < tiles; ++tile)
            activation[tile] = h->vtcm_plan.grouped_at +
                               (tile - 1) * h->vtcm_plan.grouped_stride;
    }
#endif
    const int reuse_activation = h->projection_reuse && h->projection_activation == input &&
                                 h->projection_width == width &&
                                 h->projection_rows == rows;
    if (!reuse_activation) {
        for (size_t tile = 0; tile < tiles; ++tile)
            load_activation(h->vtcm + activation[tile],
                            input + tile * rows_per_tile * width, width, rows_per_tile);
        if (h->projection_reuse) {
            h->projection_activation = input;
            h->projection_width = width;
            h->projection_rows = rows;
        }
    }
    int32_t *target = (int32_t *)h->sum;
    for (int tile = 0; tile < outputs / TILE; ++tile) {
        int weight_base = WEIGHT_AT;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_QKVO_VTCM
        if (op <= FIXED_PREFILL_O) {
            weight_base = (int)(h->vtcm_plan.qkvo_at[op] + (size_t)tile * chunk);
        } else
#endif
        {
            const uint8_t *weights = h->op[op].tiles + (size_t)tile * chunk;
            for (size_t i = 0; i < chunk / sizeof(HVX_Vector); ++i)
                ((HVX_Vector *)(h->vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
        }
        for (size_t block = 0; block < tiles; ++block) {
            for (int plane = 0; plane < 2; ++plane) {
                const int offset = (int)activation[block] + (plane ? HI_AT : LO_AT);
                hexkl_micro_hmx_acc_clear_int32();
                for (int k = 0; k < width / TILE; ++k)
                    if (hexkl_micro_hmx_mm_u8i8(h->vtcm, offset + k * ACT_TILE,
                                                weight_base + k * WEIGHT_TILE)) {
                        fixed_prefill_hmx_projection_end(h);
                        return -1;
                    }
                if (hexkl_micro_hmx_acc_read_int32(h->vtcm, CONFIG_AT,
                                                   RESULT_AT + plane * RESULT_BYTES)) {
                    fixed_prefill_hmx_projection_end(h);
                    return -1;
                }
            }
            for (size_t row = 0; row < rows_per_tile; ++row)
                merge_row_blocks((const HVX_Vector *)(h->vtcm + RESULT_AT) + row,
                                 (const HVX_Vector *)(h->vtcm + RESULT_AT + RESULT_BYTES) + row,
                                 target + (block * rows_per_tile + row) * outputs + tile * TILE);
        }
    }
    *blocks = target;
    return 0;
}
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
struct act_pack_work {
    uint8_t *vtcm;
    const uint16_t *input;
    size_t activation[FIXED_PREFILL_FFN_TILES];
    int width;
    size_t rows;
    size_t tiles;
};

int fixed_prefill_hmx_act_pack_part(const void *context, size_t first, size_t rows) {
    const struct act_pack_work *w = context;
    if (!w || !rows) return 0;
    if (w->tiles > 1) {
        const size_t first_tile = first / FIXED_PREFILL_ROWS;
        const size_t end_tile = (first + rows) / FIXED_PREFILL_ROWS;
        for (size_t t = first_tile; t < end_tile; ++t)
            load_activation_rows(w->vtcm + w->activation[t],
                                 w->input + t * FIXED_PREFILL_ROWS * (size_t)w->width,
                                 w->width, FIXED_PREFILL_ROWS, 0, FIXED_PREFILL_ROWS);
        return 0;
    }
    load_activation_rows(w->vtcm + w->activation[0], w->input, w->width, w->rows, first, rows);
    return 0;
}

int fixed_prefill_hmx_pack_activation_parallel(struct fixed_prefill_hmx *h,
                                               struct fixed_projector *pool, int op,
                                               const uint16_t *input, size_t rows) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !pool || !h->locked || op < 0 || op >= FIXED_PREFILL_OPS || !input ||
        !valid_projection_rows(op, rows) || ((uintptr_t)input & (ALIGN - 1))) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
    // R11-P1-02: Never touch VTCM or dispatch pack workers on a faulted/non-IDLE DMA engine.
    if (h->dma_state != FIXED_HMX_DMA_IDLE) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
#endif
    const int width = h->op[op].width;
    const int reuse_activation = h->projection_reuse && h->projection_activation == input &&
                                 h->projection_width == width &&
                                 h->projection_rows == rows;
    if (reuse_activation) return 0;
    struct act_pack_work work;
    memset(&work, 0, sizeof(work));
    work.vtcm = h->vtcm;
    work.input = input;
    work.width = width;
    work.rows = rows;
    work.tiles = 1;
#ifdef DECODER_BLOCK_FIXED_T512_FFN_GROUP
    if (rows > FIXED_PREFILL_ROWS) {
        work.tiles = FIXED_PREFILL_FFN_TILES;
        for (size_t tile = 1; tile < work.tiles; ++tile)
            work.activation[tile] = h->vtcm_plan.grouped_at +
                                    (tile - 1) * h->vtcm_plan.grouped_stride;
    }
#endif
    // Parallel split requires each worker's slice to be 4-row aligned (64/4=16, 256/4=64).
    if (rows % (4u * DECODER_BLOCK_FIXED_WORKERS) != 0) return 0;
    PROJ_MEASURE_START(act_mark);
    const int rc = fixed_pool_prefill_rows(pool, rows, FIXED_PREFILL_ROWS_ACT_PACK, &work);
    PROJ_MEASURE_END(PROJ_ACT_PACK, act_mark);
    if (rc) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
    h->projection_activation = input;
    h->projection_width = width;
    h->projection_rows = rows;
    h->projection_prepacked = 1;
    return 0;
}
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
static inline void dma_kick_weight_tile(struct fixed_prefill_hmx *h,
                                        volatile hexagon_udma_descriptor_type0_t *desc,
                                        const uint8_t *src, uint8_t *dst, size_t bytes) {
    desc->next = NULL;
    desc->length = (unsigned int)bytes;
    desc->desctype = HEXAGON_UDMA_DESC_DESCTYPE_TYPE0;
    desc->dstcomp = HEXAGON_UDMA_DESC_COMP_NONE;
    desc->srccomp = HEXAGON_UDMA_DESC_COMP_NONE;
    desc->dstbypass = HEXAGON_UDMA_DESC_BYPASS_OFF;
    desc->srcbypass = HEXAGON_UDMA_DESC_BYPASS_ON;
    desc->order = HEXAGON_UDMA_DESC_ORDER_ORDER;
    desc->dstate = HEXAGON_UDMA_DESC_DSTATE_INCOMPLETE;
    desc->src = (void *)(uintptr_t)src;
    desc->dst = (void *)dst;
    h->dma_state = FIXED_HMX_DMA_INFLIGHT;
    __asm__ volatile("" ::: "memory");
    Q6_dmstart_A((void *)(uintptr_t)desc);
}

static inline int dma_wait_weight_tile(struct fixed_prefill_hmx *h,
                                       const volatile hexagon_udma_descriptor_type0_t *desc) {
    const uint32_t st = (uint32_t)Q6_R_dmwait();
    __asm__ volatile("" ::: "memory");
    if (st != HEXAGON_UDMA_DM0_STATUS_IDLE || desc->dstate != HEXAGON_UDMA_DESC_DSTATE_COMPLETE) {
        h->dma_state = FIXED_HMX_DMA_FAILED_UNDRAINED;
        return -1;
    }
    h->dma_state = FIXED_HMX_DMA_IDLE;
    return 0;
}
#endif

int fixed_prefill_hmx_project_blocks_stream(struct fixed_prefill_hmx *h, int op,
                                            const uint16_t *input, size_t rows, void *cb_ctx) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !h->locked || op < 0 || op >= FIXED_PREFILL_OPS || !input ||
        !valid_projection_rows(op, rows) || ((uintptr_t)input & (ALIGN - 1))) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC) || \
    defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC)
    if (h->dma_state != FIXED_HMX_DMA_IDLE) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
#endif
    uint64_t bound;
    if (!project_blocks32_bound(h->op[op].width, &bound)) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
    const int width = h->op[op].width, outputs = h->op[op].outputs;
    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    size_t activation[FIXED_PREFILL_FFN_TILES] = {0};
    size_t tiles = 1, rows_per_tile = rows;
#ifdef DECODER_BLOCK_FIXED_T512_FFN_GROUP
    if (rows > FIXED_PREFILL_ROWS) {
        tiles = FIXED_PREFILL_FFN_TILES;
        rows_per_tile = FIXED_PREFILL_ROWS;
        for (size_t tile = 1; tile < tiles; ++tile)
            activation[tile] = h->vtcm_plan.grouped_at +
                               (tile - 1) * h->vtcm_plan.grouped_stride;
    }
#endif
    int reuse_activation = h->projection_reuse && h->projection_activation == input &&
                           h->projection_width == width &&
                           h->projection_rows == rows;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
    if (h->projection_prepacked && h->projection_activation == input &&
        h->projection_width == width && h->projection_rows == rows) {
        reuse_activation = 1;
    }
    h->projection_prepacked = 0;
#endif
    if (!reuse_activation) {
        PROJ_MEASURE_START(act_mark);
        for (size_t tile = 0; tile < tiles; ++tile)
            load_activation(h->vtcm + activation[tile],
                            input + tile * rows_per_tile * width, width, rows_per_tile);
        PROJ_MEASURE_END(PROJ_ACT_PACK, act_mark);
        if (h->projection_reuse) {
            h->projection_activation = input;
            h->projection_width = width;
            h->projection_rows = rows;
        }
    }
    int32_t *target = (int32_t *)h->sum;
    const int total_tiles = outputs / TILE;
    const int chunk_tiles = PROJ_PIPE_CHUNK_COLS / TILE;
    int chunk_start = 0;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC
    const int dma_slots[2] = {WEIGHT_AT, (int)h->vtcm_plan.weight_slot1_at};
    volatile hexagon_udma_descriptor_type0_t *const dma_descs[2] = {
        (volatile hexagon_udma_descriptor_type0_t *)h->dma_desc,
        (volatile hexagon_udma_descriptor_type0_t *)(h->dma_desc + 64),
    };
    int dma_inflight_slot = -1;
    int dma_resident = 0;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_QKVO_VTCM
    dma_resident = (op <= FIXED_PREFILL_O);
#endif
    if (!dma_resident && total_tiles > 0) {
        PROJ_MEASURE_START(kick0_mark);
        dma_kick_weight_tile(h, dma_descs[0], h->op[op].tiles, h->vtcm + dma_slots[0], chunk);
        dma_inflight_slot = 0;
        PROJ_MEASURE_END(PROJ_WEIGHT_COPY, kick0_mark);
    }
#endif
    for (int tile = 0; tile < total_tiles; ++tile) {
        int weight_base = WEIGHT_AT;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_QKVO_VTCM
        if (op <= FIXED_PREFILL_O) {
            weight_base = (int)(h->vtcm_plan.qkvo_at[op] + (size_t)tile * chunk);
        } else
#endif
        {
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC
            const int cur = tile & 1;
            const int nxt = cur ^ 1;
            PROJ_MEASURE_START(copy_mark);
            const int wait_rc = dma_wait_weight_tile(h, dma_descs[cur]);
            if (wait_rc) {
                PROJ_MEASURE_END(PROJ_WEIGHT_COPY, copy_mark);
                goto stream_fail;
            }
            dma_inflight_slot = -1;
            if (tile + 1 < total_tiles) {
                dma_kick_weight_tile(h, dma_descs[nxt], h->op[op].tiles + (size_t)(tile + 1) * chunk,
                                     h->vtcm + dma_slots[nxt], chunk);
                dma_inflight_slot = nxt;
            }
            PROJ_MEASURE_END(PROJ_WEIGHT_COPY, copy_mark);
            weight_base = dma_slots[cur];
#elif defined(DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC)
            const uint8_t *weights = h->op[op].tiles + (size_t)tile * chunk;
            volatile hexagon_udma_descriptor_type0_t *const desc0 =
                (volatile hexagon_udma_descriptor_type0_t *)h->dma_desc;
            PROJ_MEASURE_START(copy_mark);
            dma_kick_weight_tile(h, desc0, weights, h->vtcm + WEIGHT_AT, chunk);
            if (dma_wait_weight_tile(h, desc0)) {
                PROJ_MEASURE_END(PROJ_WEIGHT_COPY, copy_mark);
                fixed_prefill_hmx_projection_end(h);
                return -1;
            }
            PROJ_MEASURE_END(PROJ_WEIGHT_COPY, copy_mark);
#else
            const uint8_t *weights = h->op[op].tiles + (size_t)tile * chunk;
            PROJ_MEASURE_START(copy_mark);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_COPY4
            // Packed widths are multiples of 32: chunk is a multiple of 1024 bytes.
            HVX_Vector *const dst = (HVX_Vector *)(h->vtcm + WEIGHT_AT);
            const HVX_Vector *const src = (const HVX_Vector *)weights;
            for (size_t i = 0; i < chunk / sizeof(HVX_Vector); i += DECODER_BLOCK_FIXED_T512_PROJ_COPY_VECTORS) {
                const HVX_Vector v0 = src[i], v1 = src[i + 1];
#if DECODER_BLOCK_FIXED_T512_PROJ_COPY_VECTORS >= 4
                const HVX_Vector v2 = src[i + 2], v3 = src[i + 3];
#endif
#if DECODER_BLOCK_FIXED_T512_PROJ_COPY_VECTORS == 8
                const HVX_Vector v4 = src[i + 4], v5 = src[i + 5];
                const HVX_Vector v6 = src[i + 6], v7 = src[i + 7];
#endif
                dst[i] = v0;
                dst[i + 1] = v1;
#if DECODER_BLOCK_FIXED_T512_PROJ_COPY_VECTORS >= 4
                dst[i + 2] = v2;
                dst[i + 3] = v3;
#endif
#if DECODER_BLOCK_FIXED_T512_PROJ_COPY_VECTORS == 8
                dst[i + 4] = v4;
                dst[i + 5] = v5;
                dst[i + 6] = v6;
                dst[i + 7] = v7;
#endif
            }
#else
            for (size_t i = 0; i < chunk / sizeof(HVX_Vector); ++i)
                ((HVX_Vector *)(h->vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
#endif
            PROJ_MEASURE_END(PROJ_WEIGHT_COPY, copy_mark);
#endif
        }
        for (size_t block = 0; block < tiles; ++block) {
            for (int plane = 0; plane < 2; ++plane) {
                const int offset = (int)activation[block] + (plane ? HI_AT : LO_AT);
                PROJ_MEASURE_START(mm_mark);
                hexkl_micro_hmx_acc_clear_int32();
                for (int k = 0; k < width / TILE; ++k)
                    if (hexkl_micro_hmx_mm_u8i8(h->vtcm, offset + k * ACT_TILE,
                                                weight_base + k * WEIGHT_TILE)) {
                        goto stream_fail;
                    }
                PROJ_MEASURE_END(PROJ_HMX_MM, mm_mark);
                PROJ_MEASURE_START(read_mark);
                if (hexkl_micro_hmx_acc_read_int32(h->vtcm, CONFIG_AT,
                                                   RESULT_AT + plane * RESULT_BYTES)) {
                    goto stream_fail;
                }
                PROJ_MEASURE_END(PROJ_READBACK, read_mark);
            }
            PROJ_MEASURE_START(merge_mark);
            for (size_t row = 0; row < rows_per_tile; ++row)
                merge_row_blocks((const HVX_Vector *)(h->vtcm + RESULT_AT) + row,
                                 (const HVX_Vector *)(h->vtcm + RESULT_AT + RESULT_BYTES) + row,
                                 target + (block * rows_per_tile + row) * outputs + tile * TILE);
            PROJ_MEASURE_END(PROJ_MERGE, merge_mark);
        }
        if (cb_ctx && (tile - chunk_start + 1 == chunk_tiles || tile + 1 == total_tiles)) {
            if (fixed_prefill_proj_pipeline_publish(cb_ctx, target, (size_t)chunk_start * TILE,
                                                    (size_t)(tile + 1) * TILE)) {
                goto stream_fail;
            }
            chunk_start = tile + 1;
        }
    }
    return 0;
stream_fail:
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_ASYNC
    if (dma_inflight_slot >= 0 && h->dma_state == FIXED_HMX_DMA_INFLIGHT) {
        (void)dma_wait_weight_tile(h, dma_descs[dma_inflight_slot]);
        dma_inflight_slot = -1;
    }
#endif
    fixed_prefill_hmx_projection_end(h);
    return -1;
}
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_TILE_FUSE
static __attribute__((noinline)) int project_tile_soa_rows(
        const HVX_Vector *low_vtcm, const HVX_Vector *high_vtcm,
        size_t rows_per_tile, size_t outputs, struct fixed_encoding out,
        const struct fixed_prefill_project_channel *channel_col,
        const struct project_soa *soa, size_t col, uint16_t *codes_base) {
    const HVX_Vector zero = Q6_V_vsplat_R(0);
    const HVX_Vector limit = Q6_V_vsplat_R(1 << 22);
    const HVX_Vector neg_limit = Q6_V_vsplat_R(-(1 << 22));
    const HVX_Vector bias = Q6_V_vsplat_R((int)UINT32_C(0x80800000));
    const HVX_Vector offset = Q6_V_vsplat_R(-out.offset);
    const HVX_Vector max_code = Q6_V_vsplat_R(65535);
    const HVX_Vector margin = Q6_V_vsplat_R(4096);
    const HVX_Vector correction = *(const HVX_Vector *)(soa->correction + col);
    const HVX_Vector vm0 = *(const HVX_Vector *)(soa->m0 + col);
    const HVX_Vector vm1 = *(const HVX_Vector *)(soa->m1 + col);
    const HVX_Vector vm2 = *(const HVX_Vector *)(soa->m2 + col);
    const HVX_VectorPred vvalid = Q6_Q_vcmp_gt_VwVw(*(const HVX_Vector *)(soa->valid + col), zero);
    for (size_t row = 0; row < rows_per_tile; ++row) {
#ifdef FIXED_PREFILL_HMX_SWAP_PLANES
        const HVX_Vector p = Q6_Vw_vadd_VwVw(low_vtcm[row], Q6_Vw_vasr_VwR(high_vtcm[row], 8));
#else
        const HVX_Vector p = Q6_Vw_vadd_VwVw(high_vtcm[row], Q6_Vw_vasr_VwR(low_vtcm[row], 8));
#endif
        const HVX_Vector block = Q6_Vw_vadd_VwVw(p, correction);
        HVX_VectorPred good = Q6_Q_and_QQ(vvalid, Q6_Q_vcmp_eq_VwVw(block, Q6_Vw_vadd_VwVw_sat(p, correction)));
        good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VwVw(block, neg_limit));
        good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VwVw(limit, block));
        const HVX_VectorPair p0 = Q6_W_vmpye_VwVuh(block, vm0);
        const HVX_VectorPair p1 = Q6_W_vmpye_VwVuh(block, vm1);
        const HVX_Vector lo0 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p0), 16),
                                           Q6_Vw_vasl_VwR(Q6_V_hi_W(p0), 16));
        const HVX_Vector lo1 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p1), 16),
                                           Q6_Vw_vasl_VwR(Q6_V_hi_W(p1), 16));
        HVX_Vector low = Q6_Vw_vadd_VwVw(lo0, Q6_Vw_vasl_VwR(lo1, 16));
        HVX_Vector high = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_V_hi_W(p0), 16),
                                           Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_V_hi_W(p1), 16), 16));
        high = Q6_Vw_vadd_VwVw(high, Q6_Vuw_vlsr_VuwR(lo1, 16));
        high = Q6_Vw_vadd_VwVw(high, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(lo0, low), 1));
        high = Q6_Vw_vadd_VwVw(high, Q6_Vw_vmpyie_VwVuh(block, vm2));
        const HVX_Vector unbiased = low;
        low = Q6_Vw_vadd_VwVw(low, bias);
        high = Q6_Vw_vadd_VwVw(high, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(unbiased, low), 1));
        const HVX_Vector error = Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(block), margin);
        good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(low, error));
        good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vsub_VwVw(zero, low), error));
        HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(good), -1);
        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
        uint16_t *dst = codes_base + row * outputs;
        if (Q6_R_vextract_VR(bad, 0)) {
            int32_t partial_tmp[TILE] __attribute__((aligned(128)));
            uint16_t scratch[TILE];
            *(HVX_Vector *)partial_tmp = p;
            if (fixed_prefill_project_blocks_prepared(partial_tmp, 1, TILE, out, channel_col,
                                                      scratch, TILE, dst)) return -1;
        } else {
            const HVX_Vector result = Q6_Vw_vmin_VwVw(max_code,
                Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(high, offset)));
            const HVX_Vector packed = Q6_Vuh_vpack_VwVw_sat(result, result);
            memcpy(dst, &packed, TILE * sizeof(*dst));
        }
    }
    return 0;
}

int fixed_prefill_hmx_project_tile_soa(struct fixed_prefill_hmx *h, int op,
                                       const uint16_t *input, size_t rows,
                                       struct fixed_encoding out,
                                       const struct fixed_prefill_project_channel *channel,
                                       const struct project_soa *soa, uint16_t *codes) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !h->locked || op < 0 || op >= FIXED_PREFILL_OPS ||
        !input || !channel || !soa || !soa->memory || channel != soa->channels || !codes ||
        !valid_projection_rows(op, rows) || ((uintptr_t)input & (ALIGN - 1)) ||
        out.offset > 0 || out.offset < -65535 || !isfinite(out.scale) || !(out.scale > 0.0) ||
        !isfinite(out.scale * (double)(-out.offset > 65535 + out.offset ? -out.offset : 65535 + out.offset))) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
    uint64_t bound;
    if (!project_blocks32_bound(h->op[op].width, &bound)) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
    const int width = h->op[op].width, outputs = h->op[op].outputs;
    if ((size_t)outputs != soa->outputs || outputs % TILE) {
        fixed_prefill_hmx_projection_end(h);
        return -1;
    }
    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    size_t activation[FIXED_PREFILL_FFN_TILES] = {0};
    size_t tiles = 1, rows_per_tile = rows;
#ifdef DECODER_BLOCK_FIXED_T512_FFN_GROUP
    if (rows > FIXED_PREFILL_ROWS) {
        tiles = FIXED_PREFILL_FFN_TILES;
        rows_per_tile = FIXED_PREFILL_ROWS;
        for (size_t tile = 1; tile < tiles; ++tile)
            activation[tile] = h->vtcm_plan.grouped_at +
                               (tile - 1) * h->vtcm_plan.grouped_stride;
    }
#endif
    const int reuse_activation = h->projection_reuse && h->projection_activation == input &&
                                 h->projection_width == width &&
                                 h->projection_rows == rows;
    if (!reuse_activation) {
        for (size_t tile = 0; tile < tiles; ++tile)
            load_activation(h->vtcm + activation[tile],
                            input + tile * rows_per_tile * width, width, rows_per_tile);
        if (h->projection_reuse) {
            h->projection_activation = input;
            h->projection_width = width;
            h->projection_rows = rows;
        }
    }
    for (int tile = 0; tile < outputs / TILE; ++tile) {
        const uint8_t *weights = h->op[op].tiles + (size_t)tile * chunk;
        for (size_t i = 0; i < chunk / sizeof(HVX_Vector); ++i)
            ((HVX_Vector *)(h->vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
        const size_t col = (size_t)tile * TILE;
        for (size_t block = 0; block < tiles; ++block) {
            for (int plane = 0; plane < 2; ++plane) {
                const int offset = (int)activation[block] + (plane ? HI_AT : LO_AT);
                hexkl_micro_hmx_acc_clear_int32();
                for (int k = 0; k < width / TILE; ++k)
                    if (hexkl_micro_hmx_mm_u8i8(h->vtcm, offset + k * ACT_TILE,
                                                WEIGHT_AT + k * WEIGHT_TILE)) {
                        fixed_prefill_hmx_projection_end(h);
                        return -1;
                    }
                if (hexkl_micro_hmx_acc_read_int32(h->vtcm, CONFIG_AT,
                                                   RESULT_AT + plane * RESULT_BYTES)) {
                    fixed_prefill_hmx_projection_end(h);
                    return -1;
                }
            }
            if (project_tile_soa_rows((const HVX_Vector *)(h->vtcm + RESULT_AT),
                                      (const HVX_Vector *)(h->vtcm + RESULT_AT + RESULT_BYTES),
                                      rows_per_tile, (size_t)outputs, out, channel + col, soa, col,
                                      codes + block * rows_per_tile * (size_t)outputs + col)) {
                fixed_prefill_hmx_projection_end(h);
                return -1;
            }
        }
    }
    return 0;
}
#endif
#endif

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
int fixed_prefill_hmx_project_codes(struct fixed_prefill_hmx *h, int op,
                                    const uint16_t *input, size_t rows,
                                    const struct fixed_prefill_project_channel *channel,
                                    struct fixed_encoding out, uint16_t *codes) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !h->locked || op < 0 || op >= FIXED_PREFILL_OPS || !input ||
        !channel || !codes || !valid_projection_rows(op, rows) ||
        ((uintptr_t)input & (ALIGN - 1)) || !isfinite(out.scale) || out.scale <= 0.0 ||
        out.offset > 0 || out.offset < -65535) return -1;
    const int width = h->op[op].width, outputs = h->op[op].outputs;
    uint64_t shifted_bound;
    if (!project_blocks32_bound(width, &shifted_bound)) return -1;
    for (int col = 0; col < outputs; ++col) {
        const struct fixed_prefill_project_channel *c = channel + col;
        if (!isfinite(c->multiplier) || c->multiplier <= 0.0) return -1;
        const uint64_t correction = c->blocks < 0
            ? (uint64_t)(-(c->blocks + 1)) + 1u : (uint64_t)c->blocks;
        if (correction > (uint64_t)INT64_MAX - shifted_bound) return -1;
        const uint64_t max_blocks = correction + shifted_bound;
        if (max_blocks > (uint64_t)INT64_MAX / 256u) return -1;
        const double max_value = (double)(max_blocks * 256u) * c->multiplier;
        if (!isfinite(max_value) || max_value > DBL_MAX / 512.0) return -1;
    }

    size_t activation[FIXED_PREFILL_FFN_TILES] = {0};
    size_t tiles = 1, rows_per_tile = rows;
#ifdef DECODER_BLOCK_FIXED_T512_FFN_GROUP
    if (rows > FIXED_PREFILL_ROWS) {
        tiles = FIXED_PREFILL_FFN_TILES;
        rows_per_tile = FIXED_PREFILL_ROWS;
        for (size_t tile = 1; tile < tiles; ++tile)
            activation[tile] = h->vtcm_plan.grouped_at +
                               (tile - 1) * h->vtcm_plan.grouped_stride;
    }
#endif
    for (size_t tile = 0; tile < tiles; ++tile)
        load_activation(h->vtcm + activation[tile], input + tile * rows_per_tile * width,
                        width, rows_per_tile);

    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    for (int tile = 0; tile < outputs / TILE; ++tile) {
        const uint8_t *weights = h->op[op].tiles + (size_t)tile * chunk;
        for (size_t i = 0; i < chunk / sizeof(HVX_Vector); ++i)
            ((HVX_Vector *)(h->vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
        for (size_t block = 0; block < tiles; ++block) {
            for (int plane = 0; plane < 2; ++plane) {
                const int offset = (int)activation[block] + (plane ? HI_AT : LO_AT);
                hexkl_micro_hmx_acc_clear_int32();
                for (int k = 0; k < width / TILE; ++k)
                    if (hexkl_micro_hmx_mm_u8i8(h->vtcm, offset + k * ACT_TILE,
                                                WEIGHT_AT + k * WEIGHT_TILE)) return -1;
                if (hexkl_micro_hmx_acc_read_int32(h->vtcm, CONFIG_AT,
                                                   RESULT_AT + plane * RESULT_BYTES)) return -1;
            }
            for (size_t row = 0; row < rows_per_tile; ++row) {
                const HVX_Vector low = *((const HVX_Vector *)(h->vtcm + RESULT_AT) + row);
                const HVX_Vector high = *((const HVX_Vector *)(h->vtcm + RESULT_AT + RESULT_BYTES) + row);
                const HVX_Vector merged = Q6_Vw_vadd_VwVw(high, Q6_Vw_vasr_VwR(low, 8));
                int32_t partial[TILE] __attribute__((aligned(128)));
                *(HVX_Vector *)partial = merged;
                const size_t row_at = (block * rows_per_tile + row) * (size_t)outputs;
                const size_t col_at = (size_t)tile * TILE;
                for (size_t lane = 0; lane < TILE; ++lane)
                    if (fixed_prefill_project_code_from_blocks(
                            partial[lane], channel + col_at + lane, out,
                            codes + row_at + col_at + lane)) return -1;
            }
        }
    }
    return 0;
}
#endif

static void load_attention(uint8_t *vtcm, const uint16_t *input, size_t stride,
                           size_t rows, size_t width) {
#if defined(DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT) && defined(__HVX__)
    if (rows == ATTENTION_ROWS && width % 64 == 0) {
        for (size_t pair = 0; pair < width / 64; ++pair) {
            uint8_t *lo0 = vtcm + LO_AT + (2 * pair) * ACT_TILE;
            uint8_t *lo1 = vtcm + LO_AT + (2 * pair + 1) * ACT_TILE;
            uint8_t *hi0 = vtcm + HI_AT + (2 * pair) * ACT_TILE;
            uint8_t *hi1 = vtcm + HI_AT + (2 * pair + 1) * ACT_TILE;
            for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
                HVX_Vector v;
                memcpy(&v, input + row * stride + pair * 64, sizeof v);
                uint8_t lo_buf[128] __attribute__((aligned(128)));
                uint8_t hi_buf[128] __attribute__((aligned(128)));
                *(HVX_Vector *)lo_buf = Q6_Vb_vpacke_VhVh(v, v);
                *(HVX_Vector *)hi_buf = Q6_Vb_vpacko_VhVh(v, v);
                memcpy(lo0 + row * TILE, lo_buf, TILE);
                memcpy(lo1 + row * TILE, lo_buf + TILE, TILE);
                memcpy(hi0 + row * TILE, hi_buf, TILE);
                memcpy(hi1 + row * TILE, hi_buf + TILE, TILE);
            }
        }
        return;
    }
#endif
    for (size_t tile = 0; tile < width / TILE; ++tile)
        for (size_t row = 0; row < ATTENTION_ROWS; ++row)
            for (size_t d = 0; d < TILE; ++d) {
                const uint16_t code = row < rows ? input[row * stride + tile * TILE + d] : 0;
                vtcm[LO_AT + tile * ACT_TILE + row * TILE + d] = (uint8_t)code;
                vtcm[HI_AT + tile * ACT_TILE + row * TILE + d] = (uint8_t)(code >> 8);
            }
}

static int run_attention_tile(struct fixed_prefill_hmx *h, const uint8_t *packed,
                              size_t inner_tiles, size_t output_tile, size_t packed_stride,
                              int qk_profile, int av_profile) {
    (void)qk_profile;
    (void)av_profile;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    h->projection_rows = 0;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
    h->projection_prepacked = 0;
#endif
#endif
    const size_t chunk = inner_tiles * WEIGHT_TILE;
    size_t weight_at = WEIGHT_AT;
#ifdef DECODER_BLOCK_FIXED_T512_AV_GQA_RESIDENT
    /* AV owns both contiguous tiles until the group's seventh head completes. */
    if (av_profile) weight_at += output_tile * chunk;
#endif
    const uint8_t *weights = packed + output_tile * (packed_stride ? packed_stride : chunk);
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
    uint64_t av_pack_mark = av_profile ? fixed_ticks_now() : 0;
    uint64_t av_hmx_mark = 0;
    uint64_t av_readback_mark = 0;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_AV_GQA_RESIDENT
    if (!av_profile)
#endif
    {
        for (size_t i = 0; i < chunk / sizeof(HVX_Vector); ++i)
            ((HVX_Vector *)(h->vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
        FIXED_MEMORY_ADD(weights, av_profile ? 1 : 0, chunk);
    }
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
    if (av_profile) {
        const uint64_t now = fixed_ticks_now();
        fixed_ticks[FIXED_SEG_AV_PACK_WORK] += now - av_pack_mark;
        av_hmx_mark = now;
    }
#endif
    for (int plane = 0; plane < 2; ++plane) {
        hexkl_micro_hmx_acc_clear_int32();
        const int activation = plane ? HI_AT : LO_AT;
#ifdef DECODER_BLOCK_PROFILE
        uint64_t mark = qk_profile ? fixed_ticks_now() : 0;
#endif
        for (size_t k = 0; k < inner_tiles; ++k)
            if (hexkl_micro_hmx_mm_u8i8(h->vtcm, activation + k * ACT_TILE,
                                        weight_at + k * WEIGHT_TILE)) return -1;
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
        if (av_profile) {
            const uint64_t now = fixed_ticks_now();
            fixed_ticks[FIXED_SEG_AV_HMX_WORK] += now - av_hmx_mark;
            av_readback_mark = now;
        }
#endif
#ifdef DECODER_BLOCK_PROFILE
        if (qk_profile) {
            const uint64_t now = fixed_ticks_now();
            fixed_ticks[FIXED_SEG_ROPE_SWAP_WORK] += now - mark;
            mark = now;
        }
#endif
        if (hexkl_micro_hmx_acc_read_int32(h->vtcm, CONFIG_AT,
                                           RESULT_AT + plane * RESULT_BYTES)) return -1;
        FIXED_MEMORY_ADD(readback, av_profile ? 1 : 0, RESULT_BYTES);
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
        if (av_profile) {
            const uint64_t now = fixed_ticks_now();
            fixed_ticks[FIXED_SEG_AV_READBACK_WORK] += now - av_readback_mark;
            av_hmx_mark = now;
        }
#endif
#ifdef DECODER_BLOCK_PROFILE
        if (qk_profile) fixed_ticks[FIXED_SEG_ROPE_SIGN_MUL_WORK] += fixed_ticks_now() - mark;
#endif
    }
    return 0;
}

#ifdef DECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT
static void qk_cache_codes(struct fixed_prefill_hmx *h, double multiplier, struct fixed_encoding out,
                           const uint16_t *score_table) {
#ifdef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
    if (h->qk_multiplier == multiplier && h->qk_offset == out.offset &&
        h->qk_score_table == score_table) {
#ifdef DECODER_BLOCK_FIXED_T512_QK_VTCM_LUT
        if (!h->qk_vtcm_ready && h->vtcm) {
            memcpy(h->vtcm + h->vtcm_plan.qk_lut_at, h->qk_codes, sizeof(h->qk_codes));
            h->qk_vtcm_ready = 1;
        }
#endif
        return;
    }
#else
    (void)score_table;
    if (h->qk_multiplier == multiplier && h->qk_offset == out.offset) return;
#endif
    for (int block = -FIXED_PREFILL_QK_LUT_HALF; block < FIXED_PREFILL_QK_LUT_HALF; ++block) {
        uint16_t code = attention_blocks_code(block, multiplier, out);
#ifdef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
        if (score_table) code = score_table[code];
#endif
        h->qk_codes[block + FIXED_PREFILL_QK_LUT_HALF] = code;
    }
    h->qk_multiplier = multiplier;
    h->qk_offset = out.offset;
#ifdef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
    h->qk_score_table = score_table;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_VTCM_LUT
    if (h->vtcm) {
        memcpy(h->vtcm + h->vtcm_plan.qk_lut_at, h->qk_codes, sizeof(h->qk_codes));
        h->qk_vtcm_ready = 1;
    }
#endif
}

#ifdef FIXED_PREFILL_QK_LUT_STATS
static size_t qk_lookup_hits, qk_lookup_misses;
void fixed_prefill_qk_lut_stats(size_t *hits, size_t *misses) {
    *hits = qk_lookup_hits;
    *misses = qk_lookup_misses;
}
#endif

static void qk_readback_lut(const struct fixed_prefill_hmx *h, size_t first, size_t column,
                            const int32_t *row_correction, HVX_Vector corrections,
                            double multiplier, uint64_t integer_multiplier,
                            struct fixed_encoding out, const uint16_t *score_table, uint16_t *result) {
#ifndef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
    (void)score_table;
#endif
    const HVX_Vector *low = (const HVX_Vector *)(h->vtcm + RESULT_AT);
    const HVX_Vector *high = (const HVX_Vector *)(h->vtcm + RESULT_AT + RESULT_BYTES);
#if defined(DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT) && !defined(FIXED_PREFILL_QK_LUT_STATS) && !defined(FIXED_PREFILL_QK_STATS)
    const HVX_Vector vhalf = Q6_V_vsplat_R(FIXED_PREFILL_QK_LUT_HALF);
    const HVX_Vector vcodes = Q6_V_vsplat_R(FIXED_PREFILL_QK_LUT_CODES);
    const uint16_t *const lut = h->qk_codes;
#endif
    for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
        const size_t visible = first + row + 1;
        if (column >= visible) continue;
        const size_t count = visible - column < TILE ? visible - column : TILE;
        const HVX_Vector raw = Q6_Vw_vadd_VwVw(low[row], Q6_Vw_vasl_VwR(high[row], 8));
        const HVX_Vector centered = Q6_Vw_vadd_VwVw(raw, Q6_V_vsplat_R(row_correction[row]));
        const HVX_Vector blocks = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(centered, 8), corrections);
        uint16_t *score = result + row * ATTENTION_KEYS + column;
#if defined(DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT) && !defined(FIXED_PREFILL_QK_LUT_STATS) && !defined(FIXED_PREFILL_QK_STATS)
        const HVX_Vector vidx = Q6_Vw_vadd_VwVw(blocks, vhalf);
        HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_gt_VuwVuw(vcodes, vidx)), -1);
        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
        if (!Q6_R_vextract_VR(bad, 0)) {
            uint32_t idx[TILE] __attribute__((aligned(128)));
            *(HVX_Vector *)idx = vidx;
#ifdef DECODER_BLOCK_FIXED_T512_QK_EPILOGUE_OPT
            if (count == TILE && (((uintptr_t)score & 3) == 0)) {
                for (size_t lane = 0; lane < TILE; lane += 2) {
                    const uint32_t pair = (uint32_t)lut[idx[lane]] | ((uint32_t)lut[idx[lane + 1]] << 16);
                    memcpy(score + lane, &pair, sizeof pair);
                }
                continue;
            }
#endif
            size_t lane = 0;
            for (; lane + 4 <= count; lane += 4) {
                score[lane] = lut[idx[lane]];
                score[lane + 1] = lut[idx[lane + 1]];
                score[lane + 2] = lut[idx[lane + 2]];
                score[lane + 3] = lut[idx[lane + 3]];
            }
            for (; lane < count; ++lane) score[lane] = lut[idx[lane]];
            continue;
        }
#endif
        int32_t lanes[TILE] __attribute__((aligned(128)));
        *(HVX_Vector *)lanes = blocks;
        for (size_t lane = 0; lane < count; ++lane) {
            const int32_t block = lanes[lane];
            const uint32_t index = (uint32_t)block + FIXED_PREFILL_QK_LUT_HALF;
            if (index < FIXED_PREFILL_QK_LUT_CODES) {
                score[lane] = h->qk_codes[index];
#ifdef FIXED_PREFILL_QK_LUT_STATS
                ++qk_lookup_hits;
#endif
#ifdef FIXED_PREFILL_QK_STATS
                if (block < qk_min_blocks) qk_min_blocks = block;
                if (block > qk_max_blocks) qk_max_blocks = block;
                ++qk_fast_count;
#endif
            } else {
                uint16_t code = qk_product_code((int64_t)block * 256, 0, multiplier,
                                                integer_multiplier, out);
#ifdef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
                if (score_table) code = score_table[code];
#endif
                score[lane] = code;
#ifdef FIXED_PREFILL_QK_LUT_STATS
                ++qk_lookup_misses;
#endif
            }
        }
    }
}
#endif

static int pack_attention_weights(const int8_t *matrix, size_t width, size_t outputs,
                                  uint8_t *packed) {
    for (size_t n = 0; n < outputs / TILE; ++n)
        for (size_t k = 0; k < width / TILE; ++k)
            if (hexkl_micro_hmx_rm_to_wh_i8(packed,
                    (n * (width / TILE) + k) * WEIGHT_TILE, matrix, (int)k, (int)n,
                    (int)outputs)) return -1;
    return 0;
}

#ifdef DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
static int av_cache_codes(struct fixed_prefill_hmx *h, double multiplier, struct fixed_encoding out) {
    if (h->av_multiplier == multiplier && h->av_offset == out.offset) return 0;
    if (fixed_prefill_av_lut_build(multiplier, out, h->av_codes, FIXED_PREFILL_AV_LUT_CODES)) return -1;
    h->av_multiplier = multiplier;
    h->av_offset = out.offset;
    return 0;
}

#ifdef FIXED_PREFILL_AV_LUT_STATS
void fixed_prefill_av_lut_stats_reset(struct fixed_prefill_hmx *h) {
    if (!h) return;
    h->av_batch_rows = h->av_scalar_rows = h->av_lut_hits = h->av_lut_misses = 0;
}

void fixed_prefill_av_lut_stats(const struct fixed_prefill_hmx *h,
                                uint64_t *batch_rows, uint64_t *scalar_rows,
                                uint64_t *hits, uint64_t *misses) {
    if (!h || !batch_rows || !scalar_rows || !hits || !misses) return;
    *batch_rows = h->av_batch_rows;
    *scalar_rows = h->av_scalar_rows;
    *hits = h->av_lut_hits;
    *misses = h->av_lut_misses;
}
#endif

static int av_lut_row(struct fixed_prefill_hmx *h, const int32_t *low, const int32_t *high,
                      size_t source_group, size_t head, size_t row,
                      size_t tile, size_t visible, int64_t probability_sum,
                      const uint8_t *value, const uint32_t *prefix,
                      struct fixed_encoding pe, struct fixed_encoding ve, struct fixed_encoding out,
                      double multiplier, uint64_t hoisted_mult, uint16_t *stage) {
#ifdef DECODER_BLOCK_FIXED_T512_AV_PREFIX
    (void)value;
#else
    (void)prefix;
#endif
    (void)hoisted_mult;
    /* A 512-term U16-by-centered-U8 reduction can exceed INT32; only checked rows use HVX merging. */
    if (ve.offset < -255 || ve.offset > 0 || pe.offset < -65535 || pe.offset > 0 ||
        probability_sum < 0 || probability_sum > (int64_t)ATTENTION_KEYS * UINT16_MAX)
        return 0;
    const int64_t row_correction = 128ll * probability_sum + (int64_t)ve.offset * probability_sum;
    if (row_correction < INT32_MIN || row_correction > INT32_MAX) return 0;

#if defined(DECODER_BLOCK_FIXED_T512_AV_EPILOGUE_HVX) && defined(__HVX__) && !defined(FIXED_PREFILL_AV_LUT_STATS)
    if (pe.offset == 0 && probability_sum <= 65536 &&
        isfinite(multiplier) && multiplier > 0.0 && multiplier <= 1.0 &&
        out.offset >= -65535 && out.offset <= 0) {
#ifdef DECODER_BLOCK_FIXED_T512_AV_EPILOGUE_OPT
        const uint64_t mult = hoisted_mult;
#else
        const uint64_t mult = (uint64_t)floor(multiplier * 0x1p40);
#endif
        if (mult && mult <= (UINT64_C(1) << 40)) {
            const HVX_Vector *low_vectors = (const HVX_Vector *)low;
            const HVX_Vector *high_vectors = (const HVX_Vector *)high;
            const HVX_Vector zero = Q6_V_vzero();
            const HVX_Vector one = Q6_V_vsplat_R(1);
            const HVX_Vector vlo = low_vectors[row];
            const HVX_Vector vhi = high_vectors[row];
            /* Guard against malformed external panels overflowing INT32 before shift/add. */
            const HVX_Vector vhi_sh = Q6_Vw_vasl_VwR(vhi, 8);
            const HVX_Vector raw = Q6_Vw_vadd_VwVw(vlo, vhi_sh);
            const HVX_Vector vcorr = Q6_V_vsplat_R((int)row_correction);
            const HVX_Vector centered = Q6_Vw_vadd_VwVw(raw, vcorr);
            HVX_VectorPred ovf = Q6_Q_and_QQ(
                Q6_Q_vcmp_eq_VwVw(vhi, Q6_Vw_vasr_VwR(vhi_sh, 8)),
                Q6_Q_vcmp_eq_VwVw(raw, Q6_Vw_vadd_VwVw_sat(vlo, vhi_sh)));
            ovf = Q6_Q_and_QQ(ovf, Q6_Q_vcmp_eq_VwVw(centered, Q6_Vw_vadd_VwVw_sat(raw, vcorr)));
            HVX_Vector bad_ovf = Q6_V_vand_QR(Q6_Q_not_Q(ovf), -1);
            bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 64));
            bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 32));
            bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 16));
            bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 8));
            bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 4));
            if (!Q6_R_vextract_VR(bad_ovf, 0)) {
                const HVX_Vector block = Q6_Vw_vasr_VwR(centered, 8);
                const HVX_Vector limit = Q6_V_vsplat_R(1 << 22);
                const HVX_Vector neg_limit = Q6_V_vsplat_R(-(1 << 22));
                const HVX_Vector bias = Q6_V_vsplat_R((int)UINT32_C(0x80800000));
                const HVX_Vector margin = Q6_V_vsplat_R(4096);
                const HVX_Vector max_code = Q6_V_vsplat_R(65535);
                const HVX_Vector vm0 = Q6_V_vsplat_R((int)(mult & 65535));
                const HVX_Vector vm1 = Q6_V_vsplat_R((int)((mult >> 16) & 65535));
                const HVX_Vector vm2 = Q6_V_vsplat_R((int)((mult >> 32) & 65535));
                HVX_VectorPred good = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(block, neg_limit),
                                                  Q6_Q_vcmp_gt_VwVw(limit, block));
                const HVX_VectorPair p0 = Q6_W_vmpye_VwVuh(block, vm0);
                const HVX_VectorPair p1 = Q6_W_vmpye_VwVuh(block, vm1);
                const HVX_Vector lo0 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p0), 16),
                                                   Q6_Vw_vasl_VwR(Q6_V_hi_W(p0), 16));
                const HVX_Vector lo1 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p1), 16),
                                                   Q6_Vw_vasl_VwR(Q6_V_hi_W(p1), 16));
                HVX_Vector low32 = Q6_Vw_vadd_VwVw(lo0, Q6_Vw_vasl_VwR(lo1, 16));
                HVX_Vector high32 = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_V_hi_W(p0), 16),
                                                    Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_V_hi_W(p1), 16), 16));
                high32 = Q6_Vw_vadd_VwVw(high32, Q6_Vuw_vlsr_VuwR(lo1, 16));
                high32 = Q6_Vw_vadd_VwVw(high32, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(lo0, low32), 1));
                high32 = Q6_Vw_vadd_VwVw(high32, Q6_Vw_vmpyie_VwVuh(block, vm2));
                const HVX_Vector unbiased = low32;
                low32 = Q6_Vw_vadd_VwVw(low32, bias);
                high32 = Q6_Vw_vadd_VwVw(high32, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(unbiased, low32), 1));
                const HVX_Vector error = Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(block), margin);
                good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(low32, error));
                good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vsub_VwVw(zero, low32), error));
                const HVX_Vector result = Q6_Vw_vmin_VwVw(max_code,
                    Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(high32, Q6_V_vsplat_R(-out.offset))));
                const HVX_Vector packed = Q6_Vuh_vpack_VwVw_sat(result, result);
                uint16_t *dst = stage + row * ATTENTION_HIDDEN + head * ATTENTION_HEAD + tile * TILE;
                memcpy(dst, &packed, TILE * sizeof(*dst));
                HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(good), -1);
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
                if (Q6_R_vextract_VR(bad, 0)) {
                    int32_t bvals[TILE] __attribute__((aligned(128)));
                    int32_t flags[TILE] __attribute__((aligned(128)));
                    *(HVX_Vector *)bvals = block;
                    *(HVX_Vector *)flags = Q6_V_vmux_QVV(good, one, zero);
                    for (size_t lane = 0; lane < TILE; ++lane)
                        if (!flags[lane]) dst[lane] = attention_blocks_code(bvals[lane], multiplier, out);
                }
                return 1;
            }
        }
    }
#endif

    int32_t correction_blocks[TILE] __attribute__((aligned(128))) = {0};
#ifdef DECODER_BLOCK_FIXED_T512_AV_ZP0
    if (pe.offset != 0)
#endif
    for (size_t lane = 0; lane < TILE; ++lane) {
        const size_t d = tile * TILE + lane;
        int64_t column = 0;
#ifdef DECODER_BLOCK_FIXED_T512_AV_PREFIX
        column = prefix[(source_group * ATTENTION_ROWS + row) * ATTENTION_HEAD + d];
#else
        for (size_t col = 0; col < visible; ++col)
            column += value[col * ATTENTION_GROUPS * ATTENTION_HEAD +
                            source_group * ATTENTION_HEAD + d];
#endif
        if (column < 0 || column > (int64_t)visible * UINT8_MAX) return 0;
        const int64_t weight_sum = column + (int64_t)visible * ve.offset;
        const int64_t correction = (weight_sum * pe.offset + 127) >> 8;
        if (correction < INT32_MIN || correction > INT32_MAX) return 0;
        correction_blocks[lane] = (int32_t)correction;
    }

    for (size_t lane = 0; lane < TILE; ++lane) {
        const size_t at = row * TILE + lane;
        const int64_t raw = (int64_t)low[at] + 256ll * high[at];
        const int64_t centered = raw + row_correction;
        if (centered < INT32_MIN || centered > INT32_MAX) return 0;
    }

    const HVX_Vector *low_vectors = (const HVX_Vector *)low;
    const HVX_Vector *high_vectors = (const HVX_Vector *)high;
    const HVX_Vector raw = Q6_Vw_vadd_VwVw(low_vectors[row],
                                           Q6_Vw_vasl_VwR(high_vectors[row], 8));
    const HVX_Vector centered = Q6_Vw_vadd_VwVw(raw, Q6_V_vsplat_R((int)row_correction));
    const HVX_Vector blocks = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(centered, 8),
                                              *(const HVX_Vector *)correction_blocks);
    int32_t block_values[TILE] __attribute__((aligned(128)));
    *(HVX_Vector *)block_values = blocks;
    for (size_t lane = 0; lane < TILE; ++lane) {
        const int32_t block = block_values[lane];
        const size_t d = tile * TILE + lane;
        uint16_t code;
        const int lut_result = fixed_prefill_av_lut_code(h->av_codes, block, multiplier, out, &code);
        if (lut_result < 0) return 0;
        if (lut_result) {
#ifdef FIXED_PREFILL_AV_LUT_STATS
            ++h->av_lut_hits;
#endif
        } else {
#ifdef FIXED_PREFILL_AV_LUT_STATS
            ++h->av_lut_misses;
#endif
        }
        stage[row * ATTENTION_HIDDEN + head * ATTENTION_HEAD + d] = code;
    }
    return 1;
}
#endif

#if defined(DECODER_BLOCK_FIXED_T512_AV_ROW64_OPT) && defined(__HVX__) && !defined(FIXED_PREFILL_AV_LUT_STATS)
static __attribute__((noinline)) void av_row64_lane_repair(
        HVX_Vector block, HVX_VectorPred good, double multiplier,
        struct fixed_encoding out, uint16_t *dst) {
    int32_t bvals[TILE] __attribute__((aligned(128)));
    int32_t flags[TILE] __attribute__((aligned(128)));
    *(HVX_Vector *)bvals = block;
    *(HVX_Vector *)flags = Q6_V_vmux_QVV(good, Q6_V_vsplat_R(1), Q6_V_vzero());
    for (size_t lane = 0; lane < TILE; ++lane)
        if (!flags[lane]) dst[lane] = attention_blocks_code(bvals[lane], multiplier, out);
}

static void av_epilogue_hvx_tile_rows(
        struct fixed_prefill_hmx *h, const int32_t *low, const int32_t *high,
        size_t first, size_t source_group, size_t head, size_t tile,
        const int64_t *p_total, const uint8_t *value, const uint32_t *av_prefix,
        struct fixed_encoding pe, struct fixed_encoding ve, struct fixed_encoding out,
        double multiplier, int lut_eligible, uint16_t *stage) {
    const int batch_fast = lut_eligible && pe.offset == 0 &&
                           ve.offset >= -255 && ve.offset <= 0 &&
                           out.offset >= -65535 && out.offset <= 0 &&
                           isfinite(multiplier) && multiplier > 0.0 && multiplier <= 1.0;
    const uint64_t mult = batch_fast ? (uint64_t)floor(multiplier * 0x1p40) : 0;
    if (batch_fast && mult && mult <= (UINT64_C(1) << 40)) {
        const HVX_Vector *const low_vectors = (const HVX_Vector *)low;
        const HVX_Vector *const high_vectors = (const HVX_Vector *)high;
        const HVX_Vector zero = Q6_V_vzero();
        const HVX_Vector limit = Q6_V_vsplat_R(1 << 22);
        const HVX_Vector neg_limit = Q6_V_vsplat_R(-(1 << 22));
        const HVX_Vector bias = Q6_V_vsplat_R((int)UINT32_C(0x80800000));
        const HVX_Vector margin = Q6_V_vsplat_R(4096);
        const HVX_Vector max_code = Q6_V_vsplat_R(65535);
        const HVX_Vector vm0 = Q6_V_vsplat_R((int)(mult & 65535));
        const HVX_Vector vm1 = Q6_V_vsplat_R((int)((mult >> 16) & 65535));
        const HVX_Vector vm2 = Q6_V_vsplat_R((int)((mult >> 32) & 65535));
        const HVX_Vector v_out_off = Q6_V_vsplat_R(-out.offset);
        const int64_t corr_factor = 128ll + (int64_t)ve.offset;
        uint16_t *dst_row = stage + head * ATTENTION_HEAD + tile * TILE;
        for (size_t row = 0; row < ATTENTION_ROWS; ++row, dst_row += ATTENTION_HIDDEN) {
            const int64_t psum = p_total[row];
            if (psum >= 0 && psum <= 65536) {
                const int64_t row_corr = corr_factor * psum;
                if (row_corr >= INT32_MIN && row_corr <= INT32_MAX) {
                    const HVX_Vector vlo = low_vectors[row];
                    const HVX_Vector vhi = high_vectors[row];
                    const HVX_Vector vhi_sh = Q6_Vw_vasl_VwR(vhi, 8);
                    const HVX_Vector raw = Q6_Vw_vadd_VwVw(vlo, vhi_sh);
                    const HVX_Vector vcorr = Q6_V_vsplat_R((int)row_corr);
                    const HVX_Vector centered = Q6_Vw_vadd_VwVw(raw, vcorr);
                    HVX_VectorPred ovf = Q6_Q_and_QQ(
                        Q6_Q_vcmp_eq_VwVw(vhi, Q6_Vw_vasr_VwR(vhi_sh, 8)),
                        Q6_Q_vcmp_eq_VwVw(raw, Q6_Vw_vadd_VwVw_sat(vlo, vhi_sh)));
                    ovf = Q6_Q_and_QQ(ovf, Q6_Q_vcmp_eq_VwVw(centered, Q6_Vw_vadd_VwVw_sat(raw, vcorr)));
#ifdef DECODER_BLOCK_FIXED_T512_AV_REQUANT_MERGE
                    const HVX_Vector block = Q6_Vw_vasr_VwR(centered, 8);
                    HVX_VectorPred good = Q6_Q_and_QQ(ovf, Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(block, neg_limit),
                                                                       Q6_Q_vcmp_gt_VwVw(limit, block)));
                    const HVX_VectorPair p0 = Q6_W_vmpye_VwVuh(block, vm0);
                    const HVX_VectorPair p1 = Q6_W_vmpye_VwVuh(block, vm1);
                    const HVX_Vector lo0 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p0), 16),
                                                       Q6_Vw_vasl_VwR(Q6_V_hi_W(p0), 16));
                    const HVX_Vector lo1 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p1), 16),
                                                       Q6_Vw_vasl_VwR(Q6_V_hi_W(p1), 16));
                    HVX_Vector low32 = Q6_Vw_vadd_VwVw(lo0, Q6_Vw_vasl_VwR(lo1, 16));
                    HVX_Vector high32 = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_V_hi_W(p0), 16),
                                                        Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_V_hi_W(p1), 16), 16));
                    high32 = Q6_Vw_vadd_VwVw(high32, Q6_Vuw_vlsr_VuwR(lo1, 16));
                    high32 = Q6_Vw_vadd_VwVw(high32, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(lo0, low32), 1));
                    high32 = Q6_Vw_vadd_VwVw(high32, Q6_Vw_vmpyie_VwVuh(block, vm2));
                    const HVX_Vector unbiased = low32;
                    low32 = Q6_Vw_vadd_VwVw(low32, bias);
                    high32 = Q6_Vw_vadd_VwVw(high32, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(unbiased, low32), 1));
                    const HVX_Vector error = Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(block), margin);
                    good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(low32, error));
                    good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vsub_VwVw(zero, low32), error));
                    const HVX_Vector result = Q6_Vw_vmin_VwVw(max_code,
                        Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(high32, v_out_off)));
                    const HVX_Vector packed = Q6_Vuh_vpack_VwVw_sat(result, result);
                    memcpy(dst_row, &packed, TILE * sizeof(*dst_row));
                    HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(good), -1);
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
                    if (__builtin_expect(Q6_R_vextract_VR(bad, 0) != 0, 0)) {
                        HVX_Vector bad_ovf = Q6_V_vand_QR(Q6_Q_not_Q(ovf), -1);
                        bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 64));
                        bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 32));
                        bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 16));
                        bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 8));
                        bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 4));
                        if (Q6_R_vextract_VR(bad_ovf, 0)) {
                            av_epilogue_row_scalar(h, low + row * TILE, high + row * TILE, first, source_group,
                                                   head, tile, row, p_total, value, av_prefix, pe, ve, out,
                                                   multiplier, lut_eligible, dst_row);
                        } else {
                            av_row64_lane_repair(block, good, multiplier, out, dst_row);
                        }
                    }
                    continue;
#else
                    HVX_Vector bad_ovf = Q6_V_vand_QR(Q6_Q_not_Q(ovf), -1);
                    bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 64));
                    bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 32));
                    bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 16));
                    bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 8));
                    bad_ovf = Q6_V_vor_VV(bad_ovf, Q6_V_vror_VR(bad_ovf, 4));
                    if (__builtin_expect(!Q6_R_vextract_VR(bad_ovf, 0), 1)) {
                        const HVX_Vector block = Q6_Vw_vasr_VwR(centered, 8);
                        HVX_VectorPred good = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(block, neg_limit),
                                                          Q6_Q_vcmp_gt_VwVw(limit, block));
                        const HVX_VectorPair p0 = Q6_W_vmpye_VwVuh(block, vm0);
                        const HVX_VectorPair p1 = Q6_W_vmpye_VwVuh(block, vm1);
                        const HVX_Vector lo0 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p0), 16),
                                                           Q6_Vw_vasl_VwR(Q6_V_hi_W(p0), 16));
                        const HVX_Vector lo1 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p1), 16),
                                                           Q6_Vw_vasl_VwR(Q6_V_hi_W(p1), 16));
                        HVX_Vector low32 = Q6_Vw_vadd_VwVw(lo0, Q6_Vw_vasl_VwR(lo1, 16));
                        HVX_Vector high32 = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_V_hi_W(p0), 16),
                                                            Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_V_hi_W(p1), 16), 16));
                        high32 = Q6_Vw_vadd_VwVw(high32, Q6_Vuw_vlsr_VuwR(lo1, 16));
                        high32 = Q6_Vw_vadd_VwVw(high32, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(lo0, low32), 1));
                        high32 = Q6_Vw_vadd_VwVw(high32, Q6_Vw_vmpyie_VwVuh(block, vm2));
                        const HVX_Vector unbiased = low32;
                        low32 = Q6_Vw_vadd_VwVw(low32, bias);
                        high32 = Q6_Vw_vadd_VwVw(high32, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(unbiased, low32), 1));
                        const HVX_Vector error = Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(block), margin);
                        good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(low32, error));
                        good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vsub_VwVw(zero, low32), error));
                        const HVX_Vector result = Q6_Vw_vmin_VwVw(max_code,
                            Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(high32, v_out_off)));
                        const HVX_Vector packed = Q6_Vuh_vpack_VwVw_sat(result, result);
                        memcpy(dst_row, &packed, TILE * sizeof(*dst_row));
                        HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(good), -1);
                        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
                        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
                        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
                        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
                        bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
                        if (__builtin_expect(Q6_R_vextract_VR(bad, 0) != 0, 0))
                            av_row64_lane_repair(block, good, multiplier, out, dst_row);
                        continue;
                    }
#endif
                }
            }
            const size_t visible = first + row + 1;
            if (lut_eligible &&
                av_lut_row(h, low, high, source_group, head, row, tile, visible,
                           psum, value, av_prefix, pe, ve, out, multiplier, 0, stage)) {
                continue;
            }
            for (size_t lane = 0; lane < TILE; ++lane) {
                const size_t d = tile * TILE + lane;
                int64_t product = low[row * TILE + lane] + 256ll * high[row * TILE + lane];
#ifndef FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION
                product += 128ll * psum + (int64_t)ve.offset * psum;
#endif
                int64_t column = 0;
                if (pe.offset != 0 && av_prefix)
                    column = av_prefix[(source_group * ATTENTION_ROWS + row) * ATTENTION_HEAD + d];
                dst_row[lane] = attention_product_code(product, column + (int64_t)visible * ve.offset,
                                                       pe.offset, multiplier, out);
            }
        }
        return;
    }
    for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
        const size_t visible = first + row + 1;
        if (lut_eligible &&
            av_lut_row(h, low, high, source_group, head, row, tile, visible,
                       p_total[row], value, av_prefix, pe, ve, out, multiplier, 0, stage)) {
            continue;
        }
        for (size_t lane = 0; lane < TILE; ++lane) {
            const size_t d = tile * TILE + lane;
            int64_t product = low[row * TILE + lane] + 256ll * high[row * TILE + lane];
#ifndef FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION
            product += 128ll * p_total[row] + (int64_t)ve.offset * p_total[row];
#endif
            int64_t column = 0;
            if (pe.offset != 0 && av_prefix)
                column = av_prefix[(source_group * ATTENTION_ROWS + row) * ATTENTION_HEAD + d];
            stage[row * ATTENTION_HIDDEN + head * ATTENTION_HEAD + d] =
                attention_product_code(product, column + (int64_t)visible * ve.offset,
                                       pe.offset, multiplier, out);
        }
    }
}
#endif

static int qk_backend(struct fixed_prefill_hmx *h, const uint16_t *query,
                      size_t first, const uint8_t *key, const int32_t *key_sum,
                      struct fixed_encoding qe, struct fixed_encoding ke,
                      struct fixed_encoding out, const uint16_t *score_table, uint16_t *stage) {
#ifndef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
    (void)score_table;
#endif
    const size_t visible_max = first + ATTENTION_ROWS;
    const size_t outputs = (visible_max + TILE - 1) / TILE * TILE;
    size_t matrix_outputs = outputs;
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    if (h->panel_active) matrix_outputs = ATTENTION_ROWS;
#endif
    const size_t matrix_bytes = ATTENTION_HEAD * matrix_outputs;
#ifdef DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
    int8_t *matrix = h->qk_matrix;
    uint8_t *packed_temp = h->qk_packed;
    uint16_t *qrows = h->qk_qrows;
    if (!matrix || !packed_temp || !qrows) return -1;
#else
    int8_t *matrix = aligned_allocate(ALIGN, matrix_bytes);
    uint8_t *packed_temp = aligned_allocate(2048, matrix_bytes);
    uint16_t *qrows = aligned_allocate(ALIGN, ATTENTION_ROWS * ATTENTION_HEAD * sizeof(*qrows));
    if (!matrix || !packed_temp || !qrows) { free(qrows); free(packed_temp); free(matrix); return -1; }
#endif
    const double multiplier = qe.scale * ke.scale / out.scale;
#ifdef DECODER_BLOCK_FIXED_T512_QK_INTEGER
    const int eligible = ke.offset >= -255 && ke.offset <= 0 && isfinite(multiplier) &&
                         multiplier > 0.0 && multiplier <= 1.0;
    const uint64_t integer_multiplier = eligible ? (uint64_t)floor(multiplier * 0x1p40) : 0;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT
    const int lut_eligible = eligible && qe.offset >= -65535 && qe.offset <= 0;
    if (lut_eligible) qk_cache_codes(h, multiplier, out, score_table);
#endif
    int rc = 0;
    for (size_t group = 0; !rc && group < ATTENTION_GROUPS; ++group) {
#ifdef FIXED_PREFILL_ATTENTION_LAYOUT_MUTATION
        const size_t source_group = group ^ 1u;
#else
        const size_t source_group = group;
#endif
        memset(matrix, 0, matrix_bytes);
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
        const size_t first_col = h->panel_active ? first : 0;
        uint8_t *packed = h->panel_active
                              ? h->key_panels + group * ATTENTION_KEYS * ATTENTION_HEAD
                              : packed_temp;
#else
        const size_t first_col = 0;
        uint8_t *packed = packed_temp;
#endif
        for (size_t d = 0; d < ATTENTION_HEAD; ++d)
            for (size_t col = first_col; col < visible_max; ++col)
                matrix[d * matrix_outputs + col - first_col] =
                    (int8_t)(key[col * ATTENTION_GROUPS * ATTENTION_HEAD +
                                 source_group * ATTENTION_HEAD + d] - 128);
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
        rc = pack_attention_weights(matrix, ATTENTION_HEAD, matrix_outputs,
                                    packed + (h->panel_active ? first * ATTENTION_HEAD : 0));
#else
        rc = pack_attention_weights(matrix, ATTENTION_HEAD, matrix_outputs, packed);
#endif
        for (size_t qh = 0; !rc && qh < 7; ++qh) {
            int64_t q_total[ATTENTION_ROWS] = {0};
#if defined(DECODER_BLOCK_FIXED_T512_QK_INTEGER) && !defined(FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION)
            int64_t row_correction[ATTENTION_ROWS];
#endif
#if defined(DECODER_BLOCK_FIXED_T512_QK_EPILOGUE_OPT) && defined(__HVX__)
            {
                uint8_t *lo0 = h->vtcm + LO_AT;
                uint8_t *lo1 = h->vtcm + LO_AT + ACT_TILE;
                uint8_t *hi0 = h->vtcm + HI_AT;
                uint8_t *hi1 = h->vtcm + HI_AT + ACT_TILE;
                const size_t head_off = (group * 7 + qh) * ATTENTION_HEAD;
                for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
                    HVX_Vector v;
                    memcpy(&v, query + row * ATTENTION_HIDDEN + head_off, sizeof v);
                    uint8_t lo_buf[128] __attribute__((aligned(128)));
                    uint8_t hi_buf[128] __attribute__((aligned(128)));
                    *(HVX_Vector *)lo_buf = Q6_Vb_vpacke_VhVh(v, v);
                    *(HVX_Vector *)hi_buf = Q6_Vb_vpacko_VhVh(v, v);
                    memcpy(lo0 + row * TILE, lo_buf, TILE);
                    memcpy(lo1 + row * TILE, lo_buf + TILE, TILE);
                    memcpy(hi0 + row * TILE, hi_buf, TILE);
                    memcpy(hi1 + row * TILE, hi_buf + TILE, TILE);
                    const HVX_VectorPair exp = Q6_Wuw_vunpack_Vuh(v);
                    HVX_Vector sum = Q6_Vw_vadd_VwVw(Q6_V_lo_W(exp), Q6_V_hi_W(exp));
                    sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 64));
                    sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 32));
                    sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 16));
                    sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 8));
                    sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 4));
                    q_total[row] = (int64_t)(uint32_t)Q6_R_vextract_VR(sum, 0);
#if defined(DECODER_BLOCK_FIXED_T512_QK_INTEGER) && !defined(FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION)
                    row_correction[row] = ((int64_t)128 + ke.offset) * q_total[row];
#endif
                }
            }
#ifdef DECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT
            int32_t row_fix32[ATTENTION_ROWS];
            for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
#ifdef FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION
                row_fix32[row] = 0;
#else
                row_fix32[row] = (int32_t)row_correction[row];
#endif
            }
#endif
            FIXED_MEMORY_ADD(activation, 0, 2 * ATTENTION_ROWS * ATTENTION_HEAD);
#else
            for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
                memcpy(qrows + row * ATTENTION_HEAD,
                       query + row * ATTENTION_HIDDEN + (group * 7 + qh) * ATTENTION_HEAD,
                       ATTENTION_HEAD * sizeof(*qrows));
                for (size_t d = 0; d < ATTENTION_HEAD; ++d)
                    q_total[row] += qrows[row * ATTENTION_HEAD + d];
#if defined(DECODER_BLOCK_FIXED_T512_QK_INTEGER) && !defined(FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION)
                row_correction[row] = ((int64_t)128 + ke.offset) * q_total[row];
#endif
            }
#ifdef DECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT
            int32_t row_fix32[ATTENTION_ROWS];
            for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
#ifdef FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION
                row_fix32[row] = 0;
#else
                row_fix32[row] = (int32_t)row_correction[row];
#endif
            }
#endif
            load_attention(h->vtcm, qrows, ATTENTION_HEAD, ATTENTION_ROWS, ATTENTION_HEAD);
            FIXED_MEMORY_ADD(activation, 0, 2 * ATTENTION_ROWS * ATTENTION_HEAD);
#endif
            for (size_t tile = 0; !rc && tile < outputs / TILE; ++tile) {
                rc = run_attention_tile(h, packed, ATTENTION_HEAD / TILE, tile, 0, 1, 0);
                const int32_t *low = (const int32_t *)(h->vtcm + RESULT_AT);
                const int32_t *high = (const int32_t *)(h->vtcm + RESULT_AT + RESULT_BYTES);
#ifdef DECODER_BLOCK_FIXED_T512_QK_INTEGER
                int64_t corrections[TILE];
                if (eligible)
                    for (size_t lane = 0; lane < TILE; ++lane) {
                        const size_t col = tile * TILE + lane;
                        if (col >= visible_max) break;
                        const int64_t sum = key_sum[col * ATTENTION_GROUPS + source_group] +
                                            (int64_t)ATTENTION_HEAD * ke.offset;
                        corrections[lane] = (sum * qe.offset + 127) >> 8;
                    }
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_BLOCK_LUT
                if (!rc && lut_eligible) {
                    int32_t fix[TILE] __attribute__((aligned(128))) = {0};
                    int range_ok = 1;
                    for (size_t lane = 0; lane < TILE; ++lane) {
                        const size_t col = tile * TILE + lane;
                        if (col >= visible_max) break;
                        const int32_t sum = key_sum[col * ATTENTION_GROUPS + source_group];
                        if (sum < 0 || sum > ATTENTION_HEAD * 255) {
                            range_ok = 0;
                            break;
                        }
                        fix[lane] = (int32_t)corrections[lane];
                    }
                    if (range_ok) {
                        /* U16 x (U8 + offset) sums are bounded by 64 * 65535 * 255.
                           The centered weight halves and corrected column sums fit in INT32. */
                        FIXED_MEASURE_START(lut_mark);
                        qk_readback_lut(h, first, tile * TILE, row_fix32, *(const HVX_Vector *)fix,
                                        multiplier, integer_multiplier, out, score_table,
                                        stage + (group * 7 + qh) * ATTENTION_ROWS * ATTENTION_KEYS);
                        FIXED_MEASURE_END(ROPE_COS_MUL_WORK, lut_mark);
                        continue;
                    }
                }
#endif
                FIXED_MEASURE_START(qk_codes_mark);
                for (size_t row = 0; !rc && row < ATTENTION_ROWS; ++row) {
                    const size_t visible = first + row + 1;
                    for (size_t lane = 0; lane < TILE && tile * TILE + lane < visible; ++lane) {
                        const size_t col = tile * TILE + lane;
                        int64_t product = low[row * TILE + lane] +
                                          256ll * high[row * TILE + lane];
#ifndef FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION
#ifdef DECODER_BLOCK_FIXED_T512_QK_INTEGER
                        product += row_correction[row];
#else
                        product += 128ll * q_total[row] + (int64_t)ke.offset * q_total[row];
#endif
#endif
                        const int64_t sum = key_sum[col * ATTENTION_GROUPS + source_group] +
                                            (int64_t)ATTENTION_HEAD * ke.offset;
#ifdef DECODER_BLOCK_FIXED_T512_QK_INTEGER
                        if (eligible) {
                            uint16_t code = qk_product_code(product, corrections[lane], multiplier, integer_multiplier, out);
#ifdef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
                            if (score_table) code = score_table[code];
#endif
                            stage[((group * 7 + qh) * ATTENTION_ROWS + row) * ATTENTION_KEYS + col] = code;
                            continue;
                        }
#ifdef FIXED_PREFILL_QK_STATS
                        ++qk_fallback_count;
#endif
#endif
                        {
                            uint16_t code = attention_product_code(product, sum, qe.offset, multiplier, out);
#ifdef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
                            if (score_table) code = score_table[code];
#endif
                            stage[((group * 7 + qh) * ATTENTION_ROWS + row) * ATTENTION_KEYS + col] = code;
                        }
                    }
                }
                FIXED_MEASURE_END(ROPE_COS_MUL_WORK, qk_codes_mark);
            }
        }
    }
#ifndef DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
    free(qrows); free(packed_temp); free(matrix);
#endif
    return rc;
}

#ifdef FIXED_PREFILL_AV_FAULT_INJECTION
static int av_fault_group = -1, av_fault_head = -1, av_fault_tile = -1;
void fixed_prefill_av_fault_inject(int group, int head, int tile) {
    av_fault_group = group;
    av_fault_head = head;
    av_fault_tile = tile;
}
#endif

static int av_backend(struct fixed_prefill_hmx *h, const uint16_t *probability,
                      size_t first, const uint8_t *value, struct fixed_encoding pe,
                      struct fixed_encoding ve, struct fixed_encoding out,
                      uint16_t *stage
#ifdef DECODER_BLOCK_FIXED_T512_AV_PREFIX
                      , const uint32_t *prefix
#endif
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
                      , const struct fixed_av_panel *panel
#endif
                      ) {
    const size_t width = first + ATTENTION_ROWS;
#ifdef DECODER_BLOCK_FIXED_T512_AV_GQA_RESIDENT
    /* Bound before multiplying; use the acquired plan, not device capacity. */
    if (width > ATTENTION_KEYS || width % TILE ||
        ATTENTION_KEYS * ATTENTION_HEAD > RESULT_AT - WEIGHT_AT ||
        h->vtcm_plan.bytes < CONFIG_AT || !h->locked) return -1;
#endif
    size_t matrix_width = width;
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    if (h->panel_active) matrix_width = ATTENTION_ROWS;
#endif
    const size_t matrix_bytes = matrix_width * ATTENTION_HEAD;
#ifdef DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
#ifdef DECODER_BLOCK_FIXED_T512_AV_PREFIX
    const uint32_t *av_prefix = prefix;
#else
    const uint32_t *av_prefix = NULL;
#endif
#endif
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
    uint64_t av_pack_mark = fixed_ticks_now();
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
    (void)matrix_bytes;
    int8_t *matrix = h->av_matrix;
    uint8_t *packed = h->av_packed;
#else
    int8_t *matrix = aligned_allocate(ALIGN, matrix_bytes);
    uint8_t *packed = aligned_allocate(2048, matrix_bytes);
#endif
    int needs_activation = 1;
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
    needs_activation = !panel;
#endif
    uint16_t *activation = needs_activation
        ? aligned_allocate(ALIGN, ATTENTION_ROWS * width * sizeof(*activation)) : NULL;
    if (!matrix || !packed || (needs_activation && !activation)) {
        free(activation);
#ifndef DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
        free(packed); free(matrix);
#endif
        return -1;
    }
    const double multiplier = pe.scale * ve.scale / out.scale;
#ifdef DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
    const int lut_eligible = isfinite(multiplier) && multiplier > 0.0 &&
                             ve.offset >= -255 && ve.offset <= 0 &&
                             pe.offset >= -65535 && pe.offset <= 0;
    if (lut_eligible && av_cache_codes(h, multiplier, out)) {
        free(activation);
#ifndef DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
        free(packed); free(matrix);
#endif
        return -1;
    }
#endif
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
    fixed_ticks[FIXED_SEG_AV_PACK_WORK] += fixed_ticks_now() - av_pack_mark;
#endif
    int rc = 0;
    for (size_t group = 0; !rc && group < ATTENTION_GROUPS; ++group) {
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
        av_pack_mark = fixed_ticks_now();
#endif
#ifdef FIXED_PREFILL_ATTENTION_LAYOUT_MUTATION
        const size_t source_group = group ^ 1u;
#else
        const size_t source_group = group;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
        const size_t first_col = h->panel_active ? first : 0;
#else
        const size_t first_col = 0;
#endif
        for (size_t col = first_col; col < width; ++col)
            for (size_t d = 0; d < ATTENTION_HEAD; ++d)
                matrix[(col - first_col) * ATTENTION_HEAD + d] =
                    (int8_t)(value[col * ATTENTION_GROUPS * ATTENTION_HEAD +
                                   source_group * ATTENTION_HEAD + d] - 128);
        rc = pack_attention_weights(matrix, matrix_width, ATTENTION_HEAD, packed);
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
        uint8_t *group_packed = packed;
        size_t packed_stride = 0;
        if (!rc && h->panel_active) {
            packed_stride = (size_t)ATTENTION_KEYS / TILE * WEIGHT_TILE;
            group_packed = h->value_panels + group * ATTENTION_KEYS * ATTENTION_HEAD;
            for (size_t tile = 0; tile < ATTENTION_HEAD / TILE; ++tile)
                memcpy(group_packed + tile * packed_stride + first / TILE * WEIGHT_TILE,
                       packed + tile * (ATTENTION_ROWS / TILE) * WEIGHT_TILE,
                       (ATTENTION_ROWS / TILE) * WEIGHT_TILE);
        }
#else
        uint8_t *group_packed = packed;
        const size_t packed_stride = 0;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_AV_GQA_RESIDENT
        if (!rc) {
            const size_t chunk = width / TILE * WEIGHT_TILE;
            for (size_t tile = 0; tile < ATTENTION_HEAD / TILE; ++tile) {
                const HVX_Vector *src = (const HVX_Vector *)(group_packed +
                    tile * (packed_stride ? packed_stride : chunk));
                HVX_Vector *dst = (HVX_Vector *)(h->vtcm + WEIGHT_AT + tile * chunk);
                for (size_t i = 0; i < chunk / sizeof(*dst); ++i) dst[i] = src[i];
                FIXED_MEMORY_ADD(weights, 1, chunk);
            }
        }
#endif
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
        fixed_ticks[FIXED_SEG_AV_PACK_WORK] += fixed_ticks_now() - av_pack_mark;
#endif
        for (size_t qh = 0; !rc && qh < 7; ++qh) {
            const size_t head = group * 7 + qh;
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
            av_pack_mark = fixed_ticks_now();
#endif
#ifdef DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
            int64_t *const p_total = h->av_p_total;
            memset(p_total, 0, sizeof(h->av_p_total));
#else
            int64_t p_total[ATTENTION_ROWS] = {0};
#endif
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
            if (panel) {
                const size_t plane_bytes = width * ATTENTION_ROWS;
                const HVX_Vector *low = (const HVX_Vector *)(panel->bytes + 2 * head * plane_bytes);
                const HVX_Vector *high = low + plane_bytes / sizeof(*low);
                HVX_Vector *vtcm_low = (HVX_Vector *)(h->vtcm + LO_AT);
                HVX_Vector *vtcm_high = (HVX_Vector *)(h->vtcm + HI_AT);
                for (size_t i = 0; i < plane_bytes / sizeof(*low); ++i) {
                    vtcm_low[i] = low[i];
                    vtcm_high[i] = high[i];
                }
                FIXED_MEMORY_ADD(activation, 1, 2 * plane_bytes);
                for (size_t row = 0; row < ATTENTION_ROWS; ++row)
                    p_total[row] = panel->sums[head * ATTENTION_ROWS + row];
            } else
#endif
            {
                memset(activation, 0, ATTENTION_ROWS * width * sizeof(*activation));
                for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
                    const size_t visible = first + row + 1;
                    const uint16_t *p = probability + (head * ATTENTION_ROWS + row) * ATTENTION_KEYS;
                    memcpy(activation + row * width, p, visible * sizeof(*p));
                    for (size_t col = 0; col < visible; ++col) p_total[row] += p[col];
                }
                load_attention(h->vtcm, activation, width, ATTENTION_ROWS, width);
                FIXED_MEMORY_ADD(activation, 1, 2 * ATTENTION_ROWS * width);
            }
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
            fixed_ticks[FIXED_SEG_AV_PACK_WORK] += fixed_ticks_now() - av_pack_mark;
#endif
            for (size_t tile = 0; !rc && tile < ATTENTION_HEAD / TILE; ++tile) {
#ifdef FIXED_PREFILL_AV_FAULT_INJECTION
                if ((int)group == av_fault_group && (int)head == av_fault_head &&
                    (int)tile == av_fault_tile) rc = -1;
                else
#endif
                rc = run_attention_tile(h, group_packed, width / TILE, tile, packed_stride, 0, 1);
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
                const uint64_t av_requant_mark = fixed_ticks_now();
#endif
                const int32_t *low = (const int32_t *)(h->vtcm + RESULT_AT);
                const int32_t *high = (const int32_t *)(h->vtcm + RESULT_AT + RESULT_BYTES);
#if defined(DECODER_BLOCK_FIXED_T512_AV_ROW64_OPT) && defined(__HVX__) && !defined(FIXED_PREFILL_AV_LUT_STATS)
                if (!rc)
                    av_epilogue_hvx_tile_rows(h, low, high, first, source_group, head, tile,
                                              p_total, value, av_prefix, pe, ve, out,
                                              multiplier, lut_eligible, stage);
#else
#ifdef DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
#ifdef DECODER_BLOCK_FIXED_T512_AV_EPILOGUE_OPT
                const uint64_t av_hoisted_mult = (isfinite(multiplier) && multiplier > 0.0 && multiplier <= 1.0)
                                                     ? (uint64_t)floor(multiplier * 0x1p40)
                                                     : 0;
#else
                const uint64_t av_hoisted_mult = 0;
#endif
#endif
                for (size_t row = 0; !rc && row < ATTENTION_ROWS; ++row) {
                    const size_t visible = first + row + 1;
#ifdef DECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT
                    if (lut_eligible &&
                        av_lut_row(h, low, high, source_group, head, row, tile, visible,
                                   p_total[row], value, av_prefix, pe, ve, out, multiplier, av_hoisted_mult, stage)) {
#ifdef FIXED_PREFILL_AV_LUT_STATS
                        ++h->av_batch_rows;
#endif
                        continue;
                    }
#ifdef FIXED_PREFILL_AV_LUT_STATS
                    ++h->av_scalar_rows;
#endif
#endif
                    for (size_t lane = 0; lane < TILE; ++lane) {
                        const size_t d = tile * TILE + lane;
                        int64_t product = low[row * TILE + lane] + 256ll * high[row * TILE + lane];
#ifndef FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION
                        product += 128ll * p_total[row] + (int64_t)ve.offset * p_total[row];
#endif
                        int64_t column = 0;
#ifdef DECODER_BLOCK_FIXED_T512_AV_PREFIX
#ifdef DECODER_BLOCK_FIXED_T512_AV_ZP0
                        if (pe.offset != 0)
#endif
                        column = prefix[(source_group * ATTENTION_ROWS + row) * ATTENTION_HEAD + d];
#else
                        for (size_t col = 0; col < visible; ++col)
                            column += value[col * ATTENTION_GROUPS * ATTENTION_HEAD +
                                            source_group * ATTENTION_HEAD + d];
#endif
                        stage[row * ATTENTION_HIDDEN + head * ATTENTION_HEAD + d] =
                            attention_product_code(product, column + (int64_t)visible * ve.offset,
                                                   pe.offset, multiplier, out);
                    }
                }
#endif
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
                fixed_ticks[FIXED_SEG_AV_REQUANT_WORK] += fixed_ticks_now() - av_requant_mark;
#endif
            }
        }
    }
    free(activation);
#ifndef DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT
    free(packed); free(matrix);
#endif
    return rc;
}

#endif

#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
int fixed_prefill_hmx_attention_begin(struct fixed_prefill_hmx *h) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !h->locked || h->panel_active) return -1;
    h->qk_next = 0;
    h->av_next = 0;
    h->panel_active = 1;
    return 0;
}

void fixed_prefill_hmx_attention_end(struct fixed_prefill_hmx *h) {
    if (h) h->panel_active = 0;
}
#endif

static int hmx_qk_impl(struct fixed_prefill_hmx *h, const uint16_t *query,
                       size_t rows, size_t first, const uint8_t *key,
                       const int32_t *key_sum, struct fixed_encoding query_encoding,
                       struct fixed_encoding key_encoding, struct fixed_encoding out,
                       const uint16_t *score_table, uint16_t *score) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !h->locked || !query || !key || !key_sum || !score ||
        rows != ATTENTION_ROWS || first % ATTENTION_ROWS || first > ATTENTION_KEYS - ATTENTION_ROWS ||
        !valid_encoding(query_encoding) || !valid_encoding(key_encoding) || !valid_encoding(out)) return -1;
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    if (h->panel_active && first != h->qk_next) return -1;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    h->projection_rows = 0;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
    h->projection_prepacked = 0;
#endif
#endif
#if defined(DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT) && \
    (!defined(DECODER_BLOCK_FIXED_T512_DUMP) || DECODER_BLOCK_FIXED_T512_DUMP != 7) && \
    !defined(FIXED_PREFILL_QK_POISON_MUTATION) && !defined(FIXED_PREFILL_ATTENTION_CAUSAL_MUTATION)
    if (score_table) {
        const int rc = qk_backend(h, query, first, key, key_sum, query_encoding, key_encoding, out, score_table, score);
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
        if (!rc && h->panel_active) h->qk_next += ATTENTION_ROWS;
#endif
        return rc;
    }
#endif
    size_t count, bytes;
    if (multiply_size(ATTENTION_HEADS * ATTENTION_ROWS, ATTENTION_KEYS, &count) ||
        multiply_size(count, sizeof(uint16_t), &bytes)) return -1;
    uint16_t *stage = malloc(bytes);
    if (!stage) return -1;
#ifdef FIXED_PREFILL_QK_POISON_MUTATION
    memset(stage, 0x5a, bytes);
#else
    memset(stage, 0, bytes);
#endif
    const int rc = qk_backend(h, query, first, key, key_sum, query_encoding, key_encoding, out, score_table, stage);
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    if (!rc && h->panel_active) h->qk_next += ATTENTION_ROWS;
#endif
    if (!rc)
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == 7
        memcpy(score, stage, bytes);
#else
        for (size_t head = 0; head < ATTENTION_HEADS; ++head)
            for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
                const size_t visible = first + row + 1;
                const size_t at = (head * ATTENTION_ROWS + row) * ATTENTION_KEYS;
                memcpy(score + at, stage + at, visible * sizeof(*score));
#ifdef FIXED_PREFILL_ATTENTION_CAUSAL_MUTATION
                if (visible < ATTENTION_KEYS) score[at + visible] = 0;
#endif
            }
#endif
    free(stage);
    return rc;
}

int fixed_prefill_hmx_qk(struct fixed_prefill_hmx *h, const uint16_t *query,
                         size_t rows, size_t first, const uint8_t *key,
                         const int32_t *key_sum, struct fixed_encoding query_encoding,
                         struct fixed_encoding key_encoding, struct fixed_encoding out,
                         uint16_t *score) {
    return hmx_qk_impl(h, query, rows, first, key, key_sum, query_encoding, key_encoding, out, NULL, score);
}

#ifdef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
int fixed_prefill_hmx_qk_score(struct fixed_prefill_hmx *h, const uint16_t *query,
                               size_t rows, size_t first, const uint8_t *key,
                               const int32_t *key_sum, struct fixed_encoding query_encoding,
                               struct fixed_encoding key_encoding, struct fixed_encoding out,
                               const uint16_t *score_table, uint16_t *score) {
    if (!score_table) return -1;
    return hmx_qk_impl(h, query, rows, first, key, key_sum, query_encoding, key_encoding, out, score_table, score);
}
#ifdef DECODER_BLOCK_FIXED_T512_QK_PIPELINE
#ifdef FIXED_PREFILL_HMX_FAKE
int fixed_prefill_qk_pipeline_worker(const void *context, int worker_idx, int worker_count) {
    (void)context; (void)worker_idx; (void)worker_count;
    return 0;
}
int fixed_prefill_hmx_qk_score_pipelined(struct fixed_prefill_hmx *h, struct fixed_projector *pool,
                                         const uint16_t *query, size_t rows, size_t first,
                                         const uint8_t *key, const int32_t *key_sum,
                                         struct fixed_encoding query_encoding,
                                         struct fixed_encoding key_encoding,
                                         struct fixed_encoding out,
                                         const uint16_t *score_table, uint16_t *score) {
    (void)pool;
    return fixed_prefill_hmx_qk_score(h, query, rows, first, key, key_sum,
                                      query_encoding, key_encoding, out, score_table, score);
}
#else
#ifdef FIXED_PREFILL_QK_FAULT_INJECTION
static int qk_fault_producer_head = -1, qk_fault_producer_tile = -1;
static int qk_fault_worker_head = -1, qk_fault_after_all;
void fixed_prefill_qk_fault_inject(int producer_head, int producer_tile, int worker_head, int after_all) {
    qk_fault_producer_head = producer_head;
    qk_fault_producer_tile = producer_tile;
    qk_fault_worker_head = worker_head;
    qk_fault_after_all = after_all;
}
#endif
int fixed_prefill_qk_pipeline_worker(const void *context, int worker_idx, int worker_count) {
    const struct fixed_prefill_hmx *h = context;
#ifdef DECODER_BLOCK_FIXED_T512_QK_VTCM_LUT
    if (!h || !h->vtcm || !h->qk_vtcm_ready || worker_idx < 0 || worker_idx >= 4) return -1;
    const uint16_t *const vtcm_lut = (const uint16_t *)(h->vtcm + h->vtcm_plan.qk_lut_at);
    HVX_Vector *const vgather_dst =
        (HVX_Vector *)(h->vtcm + h->vtcm_plan.qk_scratch_at + (size_t)worker_idx * 128u);
#endif
    const size_t count = ATTENTION_ROWS / (size_t)worker_count;
    const size_t extra = ATTENTION_ROWS % (size_t)worker_count;
    const size_t w = (size_t)worker_idx;
    const size_t row_begin = w * count + (w < extra ? w : extra);
    const size_t row_end = row_begin + count + (w < extra);
    const size_t first = h->qk_pipe.first;
    const size_t outputs = h->qk_pipe.outputs;
    const double multiplier = h->qk_pipe.multiplier;
    const uint64_t integer_multiplier = h->qk_pipe.integer_multiplier;
    const struct fixed_encoding out = h->qk_pipe.out;
    const uint16_t *const score_table = h->qk_pipe.score_table;
    const uint16_t *const lut = h->qk_codes;
    uint16_t *const score_base = h->qk_pipe.score;
    const HVX_Vector vhalf = Q6_V_vsplat_R(FIXED_PREFILL_QK_LUT_HALF);
    const HVX_Vector vcodes = Q6_V_vsplat_R(FIXED_PREFILL_QK_LUT_CODES);
    int next_head = 0;
    for (;;) {
        const int ready = __atomic_load_n(&h->qk_pipe.ready_heads, __ATOMIC_ACQUIRE);
        if (next_head < ready) {
#ifdef FIXED_PREFILL_QK_FAULT_INJECTION
            if (next_head == qk_fault_worker_head) return -1;
#endif
            const int32_t *const head_blocks =
                h->qk_blocks + (size_t)next_head * ATTENTION_ROWS * ATTENTION_KEYS;
            uint16_t *const head_score =
                score_base + (size_t)next_head * ATTENTION_ROWS * ATTENTION_KEYS;
            for (size_t row = row_begin; row < row_end; ++row) {
                const size_t visible = first + row + 1;
                const int32_t *const rb = head_blocks + row * ATTENTION_KEYS;
                uint16_t *const rs = head_score + row * ATTENTION_KEYS;
                size_t col = 0;
#ifdef DECODER_BLOCK_FIXED_T512_QK_VTCM_LUT
                for (; col + 2 * TILE <= outputs && col + 2 * TILE <= visible; col += 2 * TILE) {
                    const HVX_Vector blocks0 = *(const HVX_Vector *)(rb + col);
                    const HVX_Vector blocks1 = *(const HVX_Vector *)(rb + col + TILE);
                    const HVX_Vector vidx0 = Q6_Vw_vadd_VwVw(blocks0, vhalf);
                    const HVX_Vector vidx1 = Q6_Vw_vadd_VwVw(blocks1, vhalf);
                    const HVX_VectorPred ok0 = Q6_Q_vcmp_gt_VuwVuw(vcodes, vidx0);
                    const HVX_VectorPred ok1 = Q6_Q_vcmp_gt_VuwVuw(vcodes, vidx1);
                    HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_and_QQ(ok0, ok1)), -1);
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
                    uint16_t *const dst = rs + col;
                    if (__builtin_expect(!Q6_R_vextract_VR(bad, 0), 1)) {
                        const HVX_VectorPair p_off = Q6_W_vcombine_VV(
                            Q6_Vw_vasl_VwR(vidx1, 1), Q6_Vw_vasl_VwR(vidx0, 1));
                        Q6_vgather_ARMWw(vgather_dst, (int)(uintptr_t)vtcm_lut,
                                         FIXED_PREFILL_QK_LUT_CODES * 2 - 1, p_off);
                        const HVX_Vector gathered = Q6_Vh_vdeal_Vh(*vgather_dst);
                        memcpy(dst, &gathered, 2 * TILE * sizeof(*dst));
                    } else {
                        for (size_t lane = 0; lane < 2 * TILE; ++lane) {
                            const int32_t b = rb[col + lane];
                            const uint32_t id = (uint32_t)b + FIXED_PREFILL_QK_LUT_HALF;
                            if (id < FIXED_PREFILL_QK_LUT_CODES) {
                                dst[lane] = lut[id];
                            } else {
                                uint16_t code = qk_product_code((int64_t)b * 256, 0, multiplier,
                                                                integer_multiplier, out);
                                dst[lane] = score_table[code];
                            }
                        }
                    }
                }
#endif
                for (; col < outputs && col < visible; col += TILE) {
                    const size_t n = visible - col < TILE ? visible - col : TILE;
                    const HVX_Vector blocks = *(const HVX_Vector *)(rb + col);
                    const HVX_Vector vidx = Q6_Vw_vadd_VwVw(blocks, vhalf);
                    HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_gt_VuwVuw(vcodes, vidx)), -1);
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
                    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
                    uint16_t *const dst = rs + col;
                    if (!Q6_R_vextract_VR(bad, 0)) {
#ifdef DECODER_BLOCK_FIXED_T512_QK_VTCM_LUT
                        if (n == TILE) {
                            const HVX_Vector off0 = Q6_Vw_vasl_VwR(vidx, 1);
                            const HVX_VectorPair p_off = Q6_W_vcombine_VV(off0, off0);
                            Q6_vgather_ARMWw(vgather_dst, (int)(uintptr_t)vtcm_lut,
                                             FIXED_PREFILL_QK_LUT_CODES * 2 - 1, p_off);
                            const HVX_Vector gathered = Q6_Vh_vdeal_Vh(*vgather_dst);
                            memcpy(dst, &gathered, TILE * sizeof(*dst));
                            continue;
                        }
#endif
                        uint32_t idx[TILE] __attribute__((aligned(128)));
                        *(HVX_Vector *)idx = vidx;
                        if (n == TILE && (((uintptr_t)dst & 3) == 0)) {
                            for (size_t lane = 0; lane < TILE; lane += 2) {
                                const uint32_t pair = (uint32_t)lut[idx[lane]] | ((uint32_t)lut[idx[lane + 1]] << 16);
                                memcpy(dst + lane, &pair, sizeof pair);
                            }
                        } else {
                            for (size_t lane = 0; lane < n; ++lane) dst[lane] = lut[idx[lane]];
                        }
                    } else {
                        for (size_t lane = 0; lane < n; ++lane) {
                            const int32_t b = rb[col + lane];
                            const uint32_t id = (uint32_t)b + FIXED_PREFILL_QK_LUT_HALF;
                            if (id < FIXED_PREFILL_QK_LUT_CODES) {
                                dst[lane] = lut[id];
                            } else {
                                uint16_t code = qk_product_code((int64_t)b * 256, 0, multiplier,
                                                                integer_multiplier, out);
                                dst[lane] = score_table[code];
                            }
                        }
                    }
                }
            }
            ++next_head;
            continue;
        }
        if (__atomic_load_n(&h->qk_pipe.producer_done, __ATOMIC_ACQUIRE)) {
            const int final_ready = __atomic_load_n(&h->qk_pipe.ready_heads, __ATOMIC_ACQUIRE);
            if (next_head >= final_ready) return 0;
        }
    }
}

static __attribute__((noinline)) int qk_score_pipeline_produce(
        struct fixed_prefill_hmx *h, struct fixed_projector *pool,
        const uint16_t *query, size_t first, const uint8_t *key, const int32_t *key_sum,
        struct fixed_encoding qe, struct fixed_encoding ke, struct fixed_encoding out,
        const uint16_t *score_table, uint16_t *score, size_t outputs, double multiplier);

int fixed_prefill_hmx_qk_score_pipelined(struct fixed_prefill_hmx *h, struct fixed_projector *pool,
                                         const uint16_t *query, size_t rows, size_t first,
                                         const uint8_t *key, const int32_t *key_sum,
                                         struct fixed_encoding qe, struct fixed_encoding ke,
                                         struct fixed_encoding out,
                                         const uint16_t *score_table, uint16_t *score) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !pool || !h->locked || !query || !key || !key_sum ||
        !score_table || !score || rows != ATTENTION_ROWS || first % ATTENTION_ROWS ||
        first > ATTENTION_KEYS - ATTENTION_ROWS || !valid_encoding(qe) || !valid_encoding(ke) ||
        !valid_encoding(out)) return -1;
#if defined(DECODER_BLOCK_FIXED_T512_DUMP) && DECODER_BLOCK_FIXED_T512_DUMP == 7
    return fixed_prefill_hmx_qk_score(h, query, rows, first, key, key_sum, qe, ke, out, score_table, score);
#elif defined(FIXED_PREFILL_QK_POISON_MUTATION) || defined(FIXED_PREFILL_ATTENTION_CAUSAL_MUTATION) || \
      defined(FIXED_PREFILL_ATTENTION_CORRECTION_MUTATION) || defined(FIXED_PREFILL_ATTENTION_LAYOUT_MUTATION)
    return fixed_prefill_hmx_qk_score(h, query, rows, first, key, key_sum, qe, ke, out, score_table, score);
#else
    const size_t visible_max = first + ATTENTION_ROWS;
    const size_t outputs = (visible_max + TILE - 1) / TILE * TILE;
    const double multiplier = qe.scale * ke.scale / out.scale;
    const int lut_eligible = ke.offset >= -255 && ke.offset <= 0 &&
                             qe.offset >= -65535 && qe.offset <= 0 &&
                             isfinite(multiplier) && multiplier > 0.0 && multiplier <= 1.0;
    if (!lut_eligible || !h->qk_blocks || !h->qk_matrix || !h->qk_packed)
        return fixed_prefill_hmx_qk_score(h, query, rows, first, key, key_sum, qe, ke, out, score_table, score);
    for (size_t col = 0; col < visible_max; ++col)
        for (size_t g = 0; g < ATTENTION_GROUPS; ++g) {
            const int32_t s = key_sum[col * ATTENTION_GROUPS + g];
            if (s < 0 || s > ATTENTION_HEAD * 255)
                return fixed_prefill_hmx_qk_score(h, query, rows, first, key, key_sum, qe, ke, out, score_table, score);
        }
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    if (h->panel_active && first != h->qk_next) return -1;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    h->projection_rows = 0;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
    h->projection_prepacked = 0;
#endif
#endif
    return qk_score_pipeline_produce(h, pool, query, first, key, key_sum, qe, ke, out,
                                     score_table, score, outputs, multiplier);
}

static __attribute__((noinline)) int qk_score_pipeline_produce(
        struct fixed_prefill_hmx *h, struct fixed_projector *pool,
        const uint16_t *query, size_t first, const uint8_t *key, const int32_t *key_sum,
        struct fixed_encoding qe, struct fixed_encoding ke, struct fixed_encoding out,
        const uint16_t *score_table, uint16_t *score, size_t outputs, double multiplier) {
    const size_t visible_max = first + ATTENTION_ROWS;
    const uint64_t integer_multiplier = (uint64_t)floor(multiplier * 0x1p40);
    qk_cache_codes(h, multiplier, out, score_table);
    h->qk_pipe.h = h;
    h->qk_pipe.first = first;
    h->qk_pipe.outputs = outputs;
    h->qk_pipe.multiplier = multiplier;
    h->qk_pipe.integer_multiplier = integer_multiplier;
    h->qk_pipe.out = out;
    h->qk_pipe.score_table = score_table;
    h->qk_pipe.score = score;
    h->qk_pipe.ready_heads = 0;
    h->qk_pipe.producer_done = 0;
    if (fixed_pool_bg_begin(pool, FIXED_BG_OP_QK_PIPE, h)) return -1;

    int rc = 0;
    size_t matrix_outputs = outputs;
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    if (h->panel_active) matrix_outputs = ATTENTION_ROWS;
#endif
    const size_t matrix_bytes = ATTENTION_HEAD * matrix_outputs;
    for (size_t group = 0; !rc && group < ATTENTION_GROUPS; ++group) {
        memset(h->qk_matrix, 0, matrix_bytes);
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
        const size_t first_col = h->panel_active ? first : 0;
        uint8_t *packed = h->panel_active
                              ? h->key_panels + group * ATTENTION_KEYS * ATTENTION_HEAD
                              : h->qk_packed;
#else
        const size_t first_col = 0;
        uint8_t *packed = h->qk_packed;
#endif
        for (size_t d = 0; d < ATTENTION_HEAD; ++d)
            for (size_t col = first_col; col < visible_max; ++col)
                h->qk_matrix[d * matrix_outputs + col - first_col] =
                    (int8_t)(key[col * ATTENTION_GROUPS * ATTENTION_HEAD +
                                 group * ATTENTION_HEAD + d] - 128);
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
        rc = pack_attention_weights(h->qk_matrix, ATTENTION_HEAD, matrix_outputs,
                                    packed + (h->panel_active ? first * ATTENTION_HEAD : 0));
#else
        rc = pack_attention_weights(h->qk_matrix, ATTENTION_HEAD, matrix_outputs, packed);
#endif
        /* Precompute per-column correction blocks for this KV group. */
        int32_t *const col_fix = h->qk_pipe.col_fix;
        memset(col_fix, 0, sizeof(h->qk_pipe.col_fix));
        for (size_t col = 0; col < visible_max; ++col) {
            const int64_t sum = key_sum[col * ATTENTION_GROUPS + group] +
                                (int64_t)ATTENTION_HEAD * ke.offset;
            col_fix[col] = (int32_t)((sum * qe.offset + 127) >> 8);
        }
        const size_t group_wbytes = outputs * ATTENTION_HEAD;
        if (!rc) {
            for (size_t i = 0; i < group_wbytes / sizeof(HVX_Vector); ++i)
                ((HVX_Vector *)(h->vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)packed)[i];
            FIXED_MEMORY_ADD(weights, 0, group_wbytes);
        }
        for (size_t qh = 0; !rc && qh < 7; ++qh) {
            const size_t head = group * 7 + qh;
            int32_t row_fix32[ATTENTION_ROWS];
            uint8_t *lo0 = h->vtcm + LO_AT, *lo1 = h->vtcm + LO_AT + ACT_TILE;
            uint8_t *hi0 = h->vtcm + HI_AT, *hi1 = h->vtcm + HI_AT + ACT_TILE;
            const size_t head_off = head * ATTENTION_HEAD;
            for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
                HVX_Vector v;
                memcpy(&v, query + row * ATTENTION_HIDDEN + head_off, sizeof v);
                uint8_t lo_buf[128] __attribute__((aligned(128)));
                uint8_t hi_buf[128] __attribute__((aligned(128)));
                *(HVX_Vector *)lo_buf = Q6_Vb_vpacke_VhVh(v, v);
                *(HVX_Vector *)hi_buf = Q6_Vb_vpacko_VhVh(v, v);
                memcpy(lo0 + row * TILE, lo_buf, TILE);
                memcpy(lo1 + row * TILE, lo_buf + TILE, TILE);
                memcpy(hi0 + row * TILE, hi_buf, TILE);
                memcpy(hi1 + row * TILE, hi_buf + TILE, TILE);
                const HVX_VectorPair exp = Q6_Wuw_vunpack_Vuh(v);
                HVX_Vector sum = Q6_Vw_vadd_VwVw(Q6_V_lo_W(exp), Q6_V_hi_W(exp));
                sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 64));
                sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 32));
                sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 16));
                sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 8));
                sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, 4));
                const int64_t qt = (int64_t)(uint32_t)Q6_R_vextract_VR(sum, 0);
                row_fix32[row] = (int32_t)(((int64_t)128 + ke.offset) * qt);
            }
            FIXED_MEMORY_ADD(activation, 0, 2 * ATTENTION_ROWS * ATTENTION_HEAD);
            int32_t *const head_blocks = h->qk_blocks + head * ATTENTION_ROWS * ATTENTION_KEYS;
            for (size_t tile = 0; !rc && tile < outputs / TILE; ++tile) {
#ifdef FIXED_PREFILL_QK_FAULT_INJECTION
                if ((int)head == qk_fault_producer_head && (int)tile == qk_fault_producer_tile) {
                    rc = -1;
                    break;
                }
#endif
                const int w_base = WEIGHT_AT + (int)(tile * (ATTENTION_HEAD / TILE) * WEIGHT_TILE);
                for (int plane = 0; !rc && plane < 2; ++plane) {
                    hexkl_micro_hmx_acc_clear_int32();
                    const int act_off = plane ? HI_AT : LO_AT;
                    FIXED_MEASURE_START(qk_mm_mark);
                    for (size_t k = 0; k < ATTENTION_HEAD / TILE; ++k)
                        if (hexkl_micro_hmx_mm_u8i8(h->vtcm, act_off + (int)k * ACT_TILE,
                                                    w_base + (int)k * WEIGHT_TILE)) {
                            rc = -1;
                            break;
                        }
                    FIXED_MEASURE_END(ROPE_SWAP_WORK, qk_mm_mark);
                    if (rc) break;
                    FIXED_MEASURE_START(qk_rb_mark);
                    if (hexkl_micro_hmx_acc_read_int32(h->vtcm, CONFIG_AT,
                                                       RESULT_AT + plane * RESULT_BYTES)) rc = -1;
                    FIXED_MEASURE_END(ROPE_SIGN_MUL_WORK, qk_rb_mark);
                    FIXED_MEMORY_ADD(readback, 0, RESULT_BYTES);
                }
                if (rc) break;
                const HVX_Vector *low = (const HVX_Vector *)(h->vtcm + RESULT_AT);
                const HVX_Vector *high = (const HVX_Vector *)(h->vtcm + RESULT_AT + RESULT_BYTES);
                HVX_Vector corr;
                memcpy(&corr, col_fix + tile * TILE, sizeof corr);
                const size_t col = tile * TILE;
                for (size_t row = 0; row < ATTENTION_ROWS; ++row) {
                    if (col >= first + row + 1) continue;
                    const HVX_Vector raw = Q6_Vw_vadd_VwVw(low[row], Q6_Vw_vasl_VwR(high[row], 8));
                    const HVX_Vector centered = Q6_Vw_vadd_VwVw(raw, Q6_V_vsplat_R(row_fix32[row]));
                    *(HVX_Vector *)(head_blocks + row * ATTENTION_KEYS + col) =
                        Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(centered, 8), corr);
                }
            }
            if (!rc) __atomic_store_n(&h->qk_pipe.ready_heads, (int)(head + 1), __ATOMIC_RELEASE);
        }
    }
#ifdef FIXED_PREFILL_QK_FAULT_INJECTION
    if (qk_fault_after_all) rc = -1;
#endif
    __atomic_store_n(&h->qk_pipe.producer_done, 1, __ATOMIC_RELEASE);
    const int bg_rc = fixed_pool_bg_join(pool);
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    if (!rc && !bg_rc && h->panel_active) h->qk_next += ATTENTION_ROWS;
#endif
    return (rc || bg_rc) ? -1 : 0;
#endif
}
#endif
#endif
#endif

int fixed_prefill_qk_postprocess(const uint16_t *qk, size_t rows, size_t first,
                                 const struct fixed_prefill_qk_postprocess_contract *contract,
                                 uint16_t *score) {
    if (!qk || !contract || !score || rows != ATTENTION_ROWS || first % ATTENTION_ROWS ||
        first > ATTENTION_KEYS - ATTENTION_ROWS || !valid_encoding(contract->qk) ||
        !valid_encoding(contract->attention_scale) || !valid_encoding(contract->scaled_qk) ||
        !valid_encoding(contract->scaled_qk_nfc) || !valid_encoding(contract->mask) ||
        !valid_encoding(contract->mask_nfc) || !valid_encoding(contract->masked_qk) ||
        !valid_encoding(contract->masked_qk_ncf)) return -1;
    int64_t scaled_multiplier, mask_multiplier;
    int mix_shift;
    if (mix_add_parameters(contract->scaled_qk_nfc, contract->mask_nfc,
                           contract->masked_qk, &scaled_multiplier,
                           &mask_multiplier, &mix_shift)) return -1;
    size_t count, bytes;
    if (multiply_size(ATTENTION_HEADS * rows, ATTENTION_KEYS, &count) ||
        multiply_size(count, sizeof(uint16_t), &bytes)) return -1;
    uint16_t *scaled_ncf = calloc(count, sizeof(*scaled_ncf));
    uint16_t *scaled_nfc = calloc(count, sizeof(*scaled_nfc));
    uint16_t *masked_nfc = calloc(count, sizeof(*masked_nfc));
    uint16_t *stage = malloc(bytes);
    if (!scaled_ncf || !scaled_nfc || !masked_nfc || !stage) {
        free(stage); free(masked_nfc); free(scaled_nfc); free(scaled_ncf);
        return -1;
    }
#ifndef FIXED_PREFILL_ATTENTION_SCALE_MUTATION
    const double scale = ((double)contract->attention_scale_code + contract->attention_scale.offset) *
                         contract->attention_scale.scale;
#endif
    const uint16_t mask = requantize(0.0, contract->mask);
    const uint16_t mask_nfc = requantize(((double)mask + contract->mask.offset) * contract->mask.scale,
                                         contract->mask_nfc);
    for (size_t head = 0; head < ATTENTION_HEADS; ++head)
        for (size_t row = 0; row < rows; ++row) {
            const size_t visible = first + row + 1;
            for (size_t col = 0; col < visible; ++col) {
                const size_t ncf = (head * rows + row) * ATTENTION_KEYS + col;
                const double real = ((double)qk[ncf] + contract->qk.offset) * contract->qk.scale;
#ifdef FIXED_PREFILL_ATTENTION_SCALE_MUTATION
                scaled_ncf[ncf] = requantize(real, contract->scaled_qk);
#else
                scaled_ncf[ncf] = requantize(real * scale, contract->scaled_qk);
#endif
            }
        }
    for (size_t head = 0; head < ATTENTION_HEADS; ++head)
        for (size_t row = 0; row < rows; ++row) {
            const size_t visible = first + row + 1;
            for (size_t col = 0; col < visible; ++col) {
                const size_t ncf = (head * rows + row) * ATTENTION_KEYS + col;
                const double real = ((double)scaled_ncf[ncf] + contract->scaled_qk.offset) *
                                    contract->scaled_qk.scale;
#ifdef FIXED_PREFILL_ATTENTION_REORDER_MUTATION
                scaled_nfc[ncf] = requantize(real, contract->scaled_qk_nfc);
#else
                const size_t nfc = (head * ATTENTION_KEYS + col) * rows + row;
                scaled_nfc[nfc] = requantize(real, contract->scaled_qk_nfc);
#endif
            }
        }
    for (size_t head = 0; head < ATTENTION_HEADS; ++head)
        for (size_t row = 0; row < rows; ++row) {
            const size_t visible = first + row + 1;
            for (size_t col = 0; col < visible; ++col) {
                const size_t nfc = (head * ATTENTION_KEYS + col) * rows + row;
                masked_nfc[nfc] = mix_add_code(scaled_nfc[nfc], contract->scaled_qk_nfc,
                                               scaled_multiplier, mask_nfc, contract->mask_nfc,
                                               mask_multiplier, mix_shift, contract->masked_qk);
            }
        }
    for (size_t head = 0; head < ATTENTION_HEADS; ++head)
        for (size_t row = 0; row < rows; ++row) {
            const size_t visible = first + row + 1;
            for (size_t col = 0; col < visible; ++col) {
                const size_t ncf = (head * rows + row) * ATTENTION_KEYS + col;
                const size_t nfc = (head * ATTENTION_KEYS + col) * rows + row;
                const double real = ((double)masked_nfc[nfc] + contract->masked_qk.offset) *
                                    contract->masked_qk.scale;
                stage[ncf] = requantize(real, contract->masked_qk_ncf);
            }
        }
    for (size_t head = 0; head < ATTENTION_HEADS; ++head)
        for (size_t row = 0; row < rows; ++row) {
            const size_t visible = first + row + 1;
            const size_t at = (head * rows + row) * ATTENTION_KEYS;
            memcpy(score + at, stage + at, visible * sizeof(*score));
        }
    free(stage); free(masked_nfc); free(scaled_nfc); free(scaled_ncf);
    return 0;
}

#ifdef DECODER_BLOCK_FIXED_T512_SCORE_LUT
int fixed_prefill_qk_score_table(const struct fixed_prefill_qk_postprocess_contract *c,
                                 uint16_t *table, size_t entries) {
    if (!c || !table || entries != 65536 || !valid_encoding(c->qk) ||
        !valid_encoding(c->attention_scale) || !valid_encoding(c->scaled_qk) ||
        !valid_encoding(c->scaled_qk_nfc) || !valid_encoding(c->mask) ||
        !valid_encoding(c->mask_nfc) || !valid_encoding(c->masked_qk) ||
        !valid_encoding(c->masked_qk_ncf)) return -1;
    int64_t scaled_multiplier, mask_multiplier;
    int shift;
    if (mix_add_parameters(c->scaled_qk_nfc, c->mask_nfc, c->masked_qk,
                           &scaled_multiplier, &mask_multiplier, &shift)) return -1;
    const double scale = ((double)c->attention_scale_code + c->attention_scale.offset) *
                         c->attention_scale.scale;
    const uint16_t mask = requantize(0.0, c->mask);
    const uint16_t mask_nfc = requantize(((double)mask + c->mask.offset) * c->mask.scale, c->mask_nfc);
    if (!isfinite(scale)) return -1;
    for (size_t code = 0; code < entries; ++code) {
        const double real = ((double)code + c->qk.offset) * c->qk.scale;
        const double scaled_real = real * scale;
        if (isnan(scaled_real)) return -1;
        const uint16_t scaled = requantize(scaled_real, c->scaled_qk);
        const double reordered_real = ((double)scaled + c->scaled_qk.offset) * c->scaled_qk.scale;
        const uint16_t reordered = requantize(reordered_real, c->scaled_qk_nfc);
        const uint16_t masked = mix_add_code(reordered, c->scaled_qk_nfc, scaled_multiplier,
                                              mask_nfc, c->mask_nfc, mask_multiplier, shift, c->masked_qk);
        const double output_real = ((double)masked + c->masked_qk.offset) * c->masked_qk.scale;
        table[code] = requantize(output_real, c->masked_qk_ncf);
    }
    return 0;
}

int fixed_prefill_qk_score_lookup(const uint16_t *qk, size_t rows, size_t first,
                                  const uint16_t *table, uint16_t *score) {
    if (!qk || !table || !score || rows != ATTENTION_ROWS || first % ATTENTION_ROWS ||
        first > ATTENTION_KEYS - ATTENTION_ROWS) return -1;
    for (size_t head = 0; head < ATTENTION_HEADS; ++head)
        for (size_t row = 0; row < rows; ++row) {
            const size_t at = (head * rows + row) * ATTENTION_KEYS;
            const size_t visible = first + row + 1;
            for (size_t col = 0; col < visible; ++col)
                score[at + col] = table[qk[at + col]];
        }
    return 0;
}
#endif

static int hmx_av(struct fixed_prefill_hmx *h, const uint16_t *probability,
                         size_t rows, size_t first, const uint8_t *value,
                         struct fixed_encoding probability_encoding,
                         struct fixed_encoding value_encoding, struct fixed_encoding out,
                         uint16_t *attention
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
                         , const struct fixed_av_panel *panel
#endif
                         ) {
    if (!h || h->lifecycle != FIXED_HMX_READY || !h->locked || !value || !attention ||
        rows != ATTENTION_ROWS || first % ATTENTION_ROWS || first > ATTENTION_KEYS - ATTENTION_ROWS ||
        !valid_encoding(probability_encoding) || !valid_encoding(value_encoding) ||
        !valid_encoding(out)) return -1;
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
    const uint64_t av_wrapper_mark = fixed_ticks_now();
#endif
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    if (h->panel_active && (first != h->av_next || h->qk_next < first + ATTENTION_ROWS)) return -1;
#endif
    size_t count, bytes;
    if (multiply_size(ATTENTION_ROWS, ATTENTION_HIDDEN, &count) ||
        multiply_size(count, sizeof(uint16_t), &bytes)) return -1;
#if defined(DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT) && !defined(FIXED_PREFILL_HMX_FAKE)
    uint16_t *stage = h->av_stage;
    if (!stage) return -1;
#else
    uint16_t *stage = malloc(bytes);
    if (!stage) return -1;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_AV_PREFIX
    const size_t prefix_count = ATTENTION_GROUPS * ATTENTION_ROWS * ATTENTION_HEAD;
#ifdef DECODER_BLOCK_FIXED_T512_AV_ZP0
    uint32_t *prefix = probability_encoding.offset != 0 ? malloc(prefix_count * sizeof(*prefix)) : NULL;
    if (probability_encoding.offset != 0 && !prefix) {
#if !defined(DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT) || defined(FIXED_PREFILL_HMX_FAKE)
        free(stage);
#endif
        return -1;
    }
    if (prefix) value_prefix(value, first, prefix);
#else
    uint32_t *prefix = malloc(prefix_count * sizeof(*prefix));
    if (!prefix) {
#if !defined(DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT) || defined(FIXED_PREFILL_HMX_FAKE)
        free(stage);
#endif
        return -1;
    }
    value_prefix(value, first, prefix);
#endif
#endif
#if defined(DECODER_BLOCK_PROFILE) && defined(DECODER_BLOCK_FIXED_T512)
    fixed_ticks[FIXED_SEG_AV_PACK_WORK] += fixed_ticks_now() - av_wrapper_mark;
#endif
    const int rc = av_backend(h, probability, first, value, probability_encoding,
                              value_encoding, out, stage
#ifdef DECODER_BLOCK_FIXED_T512_AV_PREFIX
                              , prefix
#endif
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
                              , panel
#endif
                              );
#ifdef DECODER_BLOCK_FIXED_T512_KV_PANELS
    if (!rc && h->panel_active) h->av_next += ATTENTION_ROWS;
#endif
    if (!rc) memcpy(attention, stage, bytes);
#ifdef DECODER_BLOCK_FIXED_T512_AV_PREFIX
    free(prefix);
#endif
#if !defined(DECODER_BLOCK_FIXED_T512_QK_WORKSPACE_OPT) || defined(FIXED_PREFILL_HMX_FAKE)
    free(stage);
#endif
    return rc;
}

int fixed_prefill_hmx_av(struct fixed_prefill_hmx *h, const uint16_t *probability,
                         size_t rows, size_t first, const uint8_t *value,
                         struct fixed_encoding probability_encoding,
                         struct fixed_encoding value_encoding, struct fixed_encoding out,
                         uint16_t *attention) {
    if (!probability) return -1;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    if (h) h->projection_rows = 0;
#endif
    return hmx_av(h, probability, rows, first, value, probability_encoding, value_encoding, out, attention
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
                   , NULL
#endif
                   );
}

#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
int fixed_prefill_hmx_av_panel(struct fixed_prefill_hmx *h, const struct fixed_av_panel *panel,
                               const uint8_t *value, struct fixed_encoding probability_encoding,
                               struct fixed_encoding value_encoding, struct fixed_encoding out,
                               uint16_t *attention) {
    if (!panel || !panel->bytes || !panel->sums || ((uintptr_t)panel->bytes & (ALIGN - 1))) return -1;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
    if (h) h->projection_rows = 0;
#endif
    return hmx_av(h, NULL, ATTENTION_ROWS, panel->first, value, probability_encoding,
                   value_encoding, out, attention, panel);
}
#endif

#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT
uint16_t *fixed_prefill_hmx_swiglu_vtcm(struct fixed_prefill_hmx *h, uint16_t **scratch_out) {
    if (!h || !h->vtcm) return NULL;
    if (scratch_out) *scratch_out = (uint16_t *)(h->vtcm + h->vtcm_plan.swiglu_scratch_at);
    return (uint16_t *)(h->vtcm + h->vtcm_plan.swiglu_lut_at);
}
#endif

#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_VTCM_LUT
uint16_t *fixed_prefill_hmx_softmax_vtcm(struct fixed_prefill_hmx *h, size_t *max_entries_out,
                                         uint16_t **scratch_out) {
    if (!h || !h->vtcm) return NULL;
    if (max_entries_out) *max_entries_out = h->vtcm_plan.softmax_max_entries;
    if (scratch_out) *scratch_out = (uint16_t *)(h->vtcm + h->vtcm_plan.softmax_scratch_at);
    return (uint16_t *)(h->vtcm + h->vtcm_plan.softmax_lut_at);
}
#endif

const int32_t *fixed_prefill_hmx_row_sums(const struct fixed_prefill_hmx *h, int op) {
    return h && op >= 0 && op < FIXED_PREFILL_OPS ? h->op[op].row_sums : NULL;
}

int fixed_prefill_hmx_width(const struct fixed_prefill_hmx *h, int op) {
    return h && op >= 0 && op < FIXED_PREFILL_OPS ? h->op[op].width : 0;
}

int fixed_prefill_hmx_outputs(const struct fixed_prefill_hmx *h, int op) {
    return h && op >= 0 && op < FIXED_PREFILL_OPS ? h->op[op].outputs : 0;
}
