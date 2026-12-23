#include "fixed_prefill_kernels.h"
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL
#include "decoder_block.h"
#if !defined(DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS) || !defined(DECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER) || \
    defined(FIXED_PREFILL_SWIGLU_STATS)
#error "parallel SwiGLU requires integer SwiGLU and row workers without shared statistics"
#endif
#endif
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
#ifndef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
#error "parallel input encoding requires the fixed row worker pool"
#endif
#include "fixed_project.h"
#endif
#include "fixed_profile.h"

#include <limits.h>
#include <math.h>
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE
#include <stdlib.h>
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE) || defined(DECODER_BLOCK_FIXED_T512_ROPE_HVX) || \
    defined(DECODER_BLOCK_FIXED_T512_SWIGLU_HVX)
#include <string.h>
#endif
#ifdef __hexagon__
#include <hexagon_types.h>
#ifdef __HVX__
#include <hvx_hexagon_protos.h>
#endif
#endif

#if defined(DECODER_BLOCK_FIXED_T512_PROJ_INTEGER) && !defined(DECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE)
#error "integer projection requires precomputation"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_CACHED) && !defined(DECODER_BLOCK_FIXED_T512_PROJ_INTEGER)
#error "cached projection requires integer projection"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_DIRECT) && \
    (!defined(DECODER_BLOCK_FIXED_T512_PROJ_CACHED) || defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX))
#error "direct projection requantization requires cached scalar projection"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS) && \
    (!defined(DECODER_BLOCK_FIXED_T512_PROJ_CACHED) || \
     (defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX) && !defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32)) || \
     defined(DECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE) || defined(FIXED_PREFILL_PROJECT_STATS))
#error "parallel rows require cached scalar requantization without per-element instrumentation"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX) && !defined(DECODER_BLOCK_FIXED_T512_PROJ_CACHED)
#error "HVX projection requantization requires cached projection"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && \
    (!defined(DECODER_BLOCK_FIXED_T512_PROJ_CACHED) || defined(DECODER_BLOCK_FIXED_T512_PROJ_DIRECT) || \
     defined(DECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE))
#error "INT32 projection blocks require cached non-direct projection"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && \
    defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 1
#error "FIXED_PREFILL_MUTATION == 1 requires raw INT64 products and is unsupported with DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE) && (!defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) || !defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX) || !defined(DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS))
#error "PROJ_NO_STAGE requires PROJ_BLOCKS32, PROJ_HVX, and PARALLEL_ROWS without PROJ_TILE_FUSE"
#endif
#if (defined(DECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER) || defined(DECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER)) && \
    !defined(DECODER_BLOCK_FIXED_T512_ROPE_MAP)
#error "integer RoPE requires the RoPE map"
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE) && \
    (!defined(DECODER_BLOCK_PROFILE) || !defined(DECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE))
#error "projection detail requires profile and projection precomputation"
#endif

#ifdef FIXED_PREFILL_PROJECT_STATS
static uint64_t project_fast_count, project_fallback_count;
static struct project_requant_stats project_requant_counters;
void fixed_prefill_project_stats_reset(void) {
    project_fast_count = project_fallback_count = 0;
    project_requant_counters = (struct project_requant_stats){0};
}
void fixed_prefill_project_stats(uint64_t *fast, uint64_t *fallback) {
    *fast = project_fast_count;
    *fallback = project_fallback_count;
}
void fixed_prefill_project_requant_stats(struct project_requant_stats *out) {
    if (out) *out = project_requant_counters;
}
void fixed_prefill_project_stats_record_vector(int all_good, uint64_t invalid_lanes) {
    ++project_requant_counters.vector_blocks;
    if (all_good) {
        ++project_requant_counters.vector_all_good;
        project_requant_counters.total_codes += 32;
        project_fast_count += 32;
    } else {
        ++project_requant_counters.vector_with_fallback;
        project_requant_counters.invalid_lanes += invalid_lanes;
    }
}
#endif

static int valid_u16_encoding(struct fixed_encoding e) {
    const int64_t low = e.offset, high = (int64_t)65535 + e.offset;
    const int64_t magnitude = -low > high ? -low : high;
    return isfinite(e.scale) && e.scale > 0.0 && e.offset <= 0 && e.offset >= -65535 &&
           isfinite(e.scale * (double)magnitude);
}

static uint16_t clamp_u16(double code) {
    return (uint16_t)(code < 0.0 ? 0 : code > 65535.0 ? 65535 : code);
}

static uint16_t node_code(double real, struct fixed_encoding e) {
    return clamp_u16(floor(real / e.scale - e.offset + 0.5));
}

static double code_real(uint16_t code, struct fixed_encoding e) {
    return e.scale * ((int64_t)code + e.offset);
}

#if defined(DECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER) || \
    defined(DECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER) || \
    defined(DECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER)
static uint64_t mul_multiplier(struct fixed_encoding left, struct fixed_encoding right,
                               struct fixed_encoding out) {
    if (left.scale < 0x1p-100 || left.scale > 0x1p100 ||
        right.scale < 0x1p-100 || right.scale > 0x1p100 ||
        out.scale < 0x1p-100 || out.scale > 0x1p100) return 0;
    const double multiplier = left.scale * right.scale / out.scale;
    if (!(multiplier > 0.0) || multiplier > 1.0) return 0;
    return (uint64_t)floor(multiplier * 0x1p32);
}

static int mul_code_try(uint16_t left_code, uint16_t right_code, struct fixed_encoding left,
                        struct fixed_encoding right, struct fixed_encoding out,
                        uint64_t multiplier, uint16_t *result) {
    const int64_t product = ((int64_t)left_code + left.offset) * ((int64_t)right_code + right.offset);
    if (multiplier && product > -(INT64_C(1) << 30) && product < (INT64_C(1) << 30)) {
        const int64_t shifted = product * (int64_t)multiplier + (INT64_C(1) << 31);
        const uint64_t remainder = (uint64_t)shifted & UINT32_MAX;
        const uint64_t error = (uint64_t)(product < 0 ? -product : product) + 65536;
        /* Bound multiplier truncation and the original binary64 expression's rounding. */
        if (remainder > error && UINT64_C(0x100000000) - remainder > error) {
            const int64_t code = (shifted >> 32) - out.offset;
            *result = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
            return 1;
        }
    }
    return 0;
}
#endif

int fixed_prefill_encode_rows(const float *input, size_t rows, size_t width,
                              struct fixed_encoding out, uint16_t *codes) {
    if (!input || !codes || !rows || !width || rows > SIZE_MAX / width || !valid_u16_encoding(out)) return -1;
    const size_t count = rows * width;
#if !defined(FIXED_RMSNORM_INPUT_MUTATION) || FIXED_RMSNORM_INPUT_MUTATION != 1
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_HVX
    return fixed_encode_host_input_hvx(input, count, out, codes);
#else
    return fixed_encode_host_input(input, count, out, codes);
#endif
#else
    const float low = (float)(out.offset * out.scale);
    const double high = ((int64_t)65535 + out.offset) * out.scale;
    const double span = high - (double)low;
    if (!isfinite(low) || !isfinite(high) || !isfinite(span) || !(span > 0.0)) return -1;
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(input[i])) return -1;
    for (size_t i = 0; i < count; ++i)
        codes[i] = clamp_u16(floor(65535.0 * ((double)input[i] - (double)low) / span + 0.5));
    return 0;
#endif
}

#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
struct fixed_input_work {
    const float *input;
    uint16_t *codes;
    size_t width;
    struct fixed_encoding out;
    struct fixed_input_range range;
    int check_only;
    int nonfinite;
};

void fixed_prefill_encode_part(const void *context, size_t first, size_t rows) {
    struct fixed_input_work *work = (struct fixed_input_work *)context;
    const size_t at = first * work->width;
    const size_t count = rows * work->width;
    if (work->check_only) {
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_HVX
        if (!fixed_input_finite_hvx(work->input + at, count))
            __atomic_store_n(&work->nonfinite, 1, __ATOMIC_RELAXED);
#else
        for (size_t i = 0; i < count; ++i) {
            if (!isfinite(work->input[at + i])) {
                __atomic_store_n(&work->nonfinite, 1, __ATOMIC_RELAXED);
                break;
            }
        }
#endif
        return;
    }
    fixed_input_encode_finite(work->input + at, count, work->range, work->out, work->codes + at);
}

int fixed_prefill_check_finite_parallel(struct fixed_projector *pool, const float *input,
                                        size_t rows, size_t width) {
    if (!pool || !input || !rows || !width || rows > SIZE_MAX / width) return -1;
    struct fixed_input_work work = {.input = input, .width = width, .check_only = 1, .nonfinite = 0};
    FIXED_MEASURE_START(check_mark);
    const int status = fixed_pool_prefill_rows(pool, rows, FIXED_PREFILL_ROWS_ENCODE, &work);
    FIXED_MEASURE_END(INPUT_CHECK, check_mark);
    if (status) return -1;
    return __atomic_load_n(&work.nonfinite, __ATOMIC_RELAXED) ? -2 : 0;
}

int fixed_prefill_encode_parallel_checked(struct fixed_projector *pool, const float *input,
                                          size_t rows, size_t width, struct fixed_encoding out,
                                          uint16_t *codes) {
    struct fixed_input_work work = {.input = input, .codes = codes, .width = width, .out = out, .check_only = 0};
    if (!pool || !input || !codes || !rows || !width || rows > SIZE_MAX / width ||
        !valid_u16_encoding(out) || fixed_input_range_prepare(out, &work.range)) return -1;
    FIXED_MEASURE_START(encode_mark);
    const int status = fixed_pool_prefill_rows(pool, rows, FIXED_PREFILL_ROWS_ENCODE, &work);
    FIXED_MEASURE_END(INPUT_ENCODE, encode_mark);
    return status;
}

int fixed_prefill_encode_parallel(struct fixed_projector *pool, const float *input, size_t rows,
                                  size_t width, struct fixed_encoding out, uint16_t *codes) {
    if (!pool || !input || !codes || !rows || !width || rows > SIZE_MAX / width ||
        !valid_u16_encoding(out)) return -1;
    const int check_rc = fixed_prefill_check_finite_parallel(pool, input, rows, width);
    if (check_rc) return check_rc;
    return fixed_prefill_encode_parallel_checked(pool, input, rows, width, out, codes);
}
#endif

#ifndef DECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE
static int project_one(int64_t product, int32_t weight_sum, float weight_scale,
                       struct fixed_encoding in, struct fixed_encoding out, uint16_t *code) {
    if (!isfinite(weight_scale) || !(weight_scale > 0.0f)) return -1;
    const int64_t correction = (int64_t)weight_sum * in.offset;
    const int64_t a = product >> 8;
    const int64_t b = (correction + 127) >> 8;
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return -1;
    const int64_t blocks = a + b;
    if (blocks > INT64_MAX / 256 || blocks < INT64_MIN / 256) return -1;
#if defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 1
    const int64_t acc = product + correction;
#else
    const int64_t acc = blocks * 256;
#endif
    const double multiplier = (double)weight_scale * in.scale / out.scale;
    const double value = (double)acc * multiplier;
    if (!isfinite(multiplier) || !isfinite(value)) return -1;
    const double recovered = floor(floor(value * 256.0 + 0.5) / 256.0 + 0.5) - out.offset;
    if (!isfinite(recovered)) return -1;
    *code = clamp_u16(recovered);
    return 0;
}
#endif

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE
int fixed_prefill_project_prepare(const int32_t *row_sum, const float *weight_scale, size_t outputs,
                                  struct fixed_encoding in, struct fixed_encoding out,
                                  struct fixed_prefill_project_channel *channel) {
    if (!row_sum || !weight_scale || !channel || !outputs ||
        !valid_u16_encoding(in) || !valid_u16_encoding(out)) return -1;
    for (size_t col = 0; col < outputs; ++col) {
        if (!isfinite(weight_scale[col]) || !(weight_scale[col] > 0.0f)) return -1;
        channel[col].correction = (int64_t)row_sum[col] * in.offset;
        channel[col].blocks = (channel[col].correction + 127) >> 8;
        channel[col].multiplier = (double)weight_scale[col] * in.scale / out.scale;
        if (!isfinite(channel[col].multiplier)) return -1;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_INTEGER
        channel[col].integer_multiplier = channel[col].multiplier <= 1.0
            ? (uint64_t)floor(channel[col].multiplier * 0x1p40) : 0;
#endif
    }
    return 0;
}

static int project_calculate(const int64_t *sum, size_t rows, size_t outputs,
                             struct fixed_encoding out,
                             const struct fixed_prefill_project_channel *channel,
                             uint16_t *stage) {
#ifdef FIXED_PREFILL_PROJECT_STATS
    uint64_t fast_count = 0, fallback_count = 0;
#endif
    int status = -1;
    for (size_t row = 0; row < rows; ++row)
        for (size_t col = 0; col < outputs; ++col) {
            const size_t i = row * outputs + col;
            const int64_t a = sum[i] >> 8, b = channel[col].blocks;
            if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) goto done;
            const int64_t blocks = a + b;
            if (blocks > INT64_MAX / 256 || blocks < INT64_MIN / 256) goto done;
#if defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 1
            const int64_t acc = sum[i] + channel[col].correction;
#else
            const int64_t acc = blocks * 256;
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_INTEGER) && \
    (!defined(FIXED_PREFILL_MUTATION) || FIXED_PREFILL_MUTATION != 1)
            if (fixed_prefill_integer_requant(blocks, channel[col].integer_multiplier, out.offset, &stage[i])) {
#ifdef FIXED_PREFILL_PROJECT_STATS
                ++fast_count;
#endif
                continue;
            }
#endif
#ifdef FIXED_PREFILL_PROJECT_STATS
            ++fallback_count;
#endif
            const double value = (double)acc * channel[col].multiplier;
            if (!isfinite(value)) goto done;
            const double recovered = floor(floor(value * 256.0 + 0.5) / 256.0 + 0.5) - out.offset;
            if (!isfinite(recovered)) goto done;
            stage[i] = clamp_u16(recovered);
        }
    status = 0;
done:
#ifdef FIXED_PREFILL_PROJECT_STATS
    project_fast_count += fast_count;
    project_fallback_count += fallback_count;
#endif
    return status;
}

#if defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX) && !defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(__HVX__) && \
    (!defined(FIXED_PREFILL_MUTATION) || FIXED_PREFILL_MUTATION != 1)
static int project_calculate_hvx(const int64_t *sum, size_t rows, size_t outputs,
                                 struct fixed_encoding out,
                                 const struct fixed_prefill_project_channel *channel,
                                 uint16_t *stage) {
    int32_t blocks32[32] __attribute__((aligned(128)));
    int32_t multiplier_lo[32] __attribute__((aligned(128)));
    int32_t multiplier_hi[32] __attribute__((aligned(128)));
    uint32_t product_lo_low[32] __attribute__((aligned(128)));
    int32_t product_lo_high[32] __attribute__((aligned(128)));
    uint32_t product_hi_low[32] __attribute__((aligned(128)));
    int32_t product_hi_high[32] __attribute__((aligned(128)));
#ifdef FIXED_PREFILL_PROJECT_STATS
    uint64_t fast_count = 0, fallback_count = 0;
#endif
    int status = -1;
    for (size_t row = 0; row < rows; ++row) {
        size_t col = 0;
        for (; col + 32 <= outputs; col += 32) {
            for (size_t lane = 0; lane < 32; ++lane) {
                const int64_t a = sum[row * outputs + col + lane] >> 8;
                const int64_t b = channel[col + lane].blocks;
                if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) goto done;
                const int64_t blocks = a + b;
                if (blocks > INT64_MAX / 256 || blocks < INT64_MIN / 256) goto done;
                const uint64_t multiplier = channel[col + lane].integer_multiplier;
                if (multiplier && blocks > -(INT64_C(1) << 22) && blocks < (INT64_C(1) << 22)) {
                    blocks32[lane] = (int32_t)blocks;
                    multiplier_lo[lane] = (int32_t)(multiplier & UINT64_C(0xffff));
                    multiplier_hi[lane] = (int32_t)(multiplier >> 16);
                } else {
                    blocks32[lane] = 0;
                    multiplier_lo[lane] = multiplier_hi[lane] = 0;
                }
            }
            const HVX_Vector vb = *(const HVX_Vector *)blocks32;
            const HVX_Vector vl = *(const HVX_Vector *)multiplier_lo;
            const HVX_Vector vh = *(const HVX_Vector *)multiplier_hi;
            const HVX_VectorPair lo = Q6_W_vmpyoacc_WVwVh(Q6_W_vmpye_VwVuh(vb, vl), vb, vl);
            const HVX_VectorPair hi = Q6_W_vmpyoacc_WVwVh(Q6_W_vmpye_VwVuh(vb, vh), vb, vh);
            *(HVX_Vector *)product_lo_low = Q6_V_lo_W(lo);
            *(HVX_Vector *)product_lo_high = Q6_V_hi_W(lo);
            *(HVX_Vector *)product_hi_low = Q6_V_lo_W(hi);
            *(HVX_Vector *)product_hi_high = Q6_V_hi_W(hi);
            for (size_t lane = 0; lane < 32; ++lane) {
                const size_t i = row * outputs + col + lane;
                const struct fixed_prefill_project_channel *c = &channel[col + lane];
                const int64_t blocks = (sum[i] >> 8) + c->blocks;
                const int64_t low = (int64_t)product_lo_high[lane] * INT64_C(0x100000000) + product_lo_low[lane];
                const int64_t high = (int64_t)product_hi_high[lane] * INT64_C(0x100000000) + product_hi_low[lane];
                if (c->integer_multiplier && blocks > -(INT64_C(1) << 22) &&
                    blocks < (INT64_C(1) << 22) &&
                    fixed_prefill_integer_requant_product(blocks, low + high * 65536,
                                                          out.offset, &stage[i])) {
#ifdef FIXED_PREFILL_PROJECT_STATS
                    ++fast_count;
#endif
                    continue;
                }
#ifdef FIXED_PREFILL_PROJECT_STATS
                ++fallback_count;
#endif
                const double value = (double)(blocks * 256) * c->multiplier;
                if (!isfinite(value)) goto done;
                const double recovered = floor(floor(value * 256.0 + 0.5) / 256.0 + 0.5) - out.offset;
                if (!isfinite(recovered)) goto done;
                stage[i] = clamp_u16(recovered);
            }
        }
        if (col < outputs &&
            project_calculate(sum + row * outputs + col, 1, outputs - col, out, channel + col,
                              stage + row * outputs + col)) goto done;
    }
    status = 0;
done:
#ifdef FIXED_PREFILL_PROJECT_STATS
    project_fast_count += fast_count;
    project_fallback_count += fallback_count;
#endif
    return status;
}
#endif

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
int fixed_prefill_project_code_from_blocks(int32_t partial_blocks,
                                           const struct fixed_prefill_project_channel *channel,
                                           struct fixed_encoding out, uint16_t *code) {
    if (!channel || !code || !isfinite(channel->multiplier) || channel->multiplier <= 0.0 ||
        out.offset > 0 || out.offset < -65535) return -1;
    if ((partial_blocks > 0 && channel->blocks > INT64_MAX - partial_blocks) ||
        (partial_blocks < 0 && channel->blocks < INT64_MIN - partial_blocks)) return -1;
    const int64_t blocks = channel->blocks + (int64_t)partial_blocks;
    if (blocks > INT64_MAX / 256 || blocks < INT64_MIN / 256) return -1;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_INTEGER
    if (fixed_prefill_integer_requant(blocks, channel->integer_multiplier, out.offset, code)) {
#ifdef FIXED_PREFILL_PROJECT_STATS
        ++project_fast_count;
#endif
        return 0;
    }
#endif
    const double value = (double)(blocks * 256) * channel->multiplier;
    if (!isfinite(value)) return -1;
    const double recovered = floor(floor(value * 256.0 + 0.5) / 256.0 + 0.5) - out.offset;
    if (!isfinite(recovered)) return -1;
    *code = clamp_u16(recovered);
#ifdef FIXED_PREFILL_PROJECT_STATS
    ++project_fallback_count;
#endif
    return 0;
}
#endif

int fixed_prefill_project_prepared(const int64_t *sum, size_t rows, size_t outputs,
                                   struct fixed_encoding out,
                                   const struct fixed_prefill_project_channel *channel,
                                   uint16_t *stage, size_t stage_count, uint16_t *codes) {
    if (!sum || !channel || !stage || !codes || stage == codes || !rows || !outputs ||
        rows > SIZE_MAX / outputs || rows * outputs > SIZE_MAX / sizeof(*stage) ||
        stage_count < rows * outputs || !valid_u16_encoding(out)) return -1;
    const size_t bytes = rows * outputs * sizeof(*stage);
    const uintptr_t a = (uintptr_t)stage, b = (uintptr_t)codes;
    if ((a < b ? b - a : a - b) < bytes) return -1;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE
    FIXED_MEASURE_START(compute_mark);
#endif
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_HVX) && !defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) && defined(__HVX__) && \
    (!defined(FIXED_PREFILL_MUTATION) || FIXED_PREFILL_MUTATION != 1)
    if (project_calculate_hvx(sum, rows, outputs, out, channel, stage)) return -1;
#else
    if (project_calculate(sum, rows, outputs, out, channel, stage)) return -1;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE
    FIXED_MEASURE_END(ROPE_SIN_MUL_WORK, compute_mark);
    FIXED_MEASURE_START(commit_mark);
#endif
    memcpy(codes, stage, bytes);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE
    FIXED_MEASURE_END(ROPE_ADD_WORK, commit_mark);
#endif
    return 0;
}

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
int fixed_prefill_project_blocks_prepared(const int32_t *partial, size_t rows, size_t outputs,
                                          struct fixed_encoding out,
                                          const struct fixed_prefill_project_channel *channel,
                                          uint16_t *stage, size_t stage_count, uint16_t *codes) {
    if (!partial || !channel || !stage || !codes || stage == codes || !rows || !outputs ||
        rows > SIZE_MAX / outputs || rows * outputs > SIZE_MAX / sizeof(*stage) ||
        stage_count < rows * outputs || !valid_u16_encoding(out)) return -1;
    const size_t bytes = rows * outputs * sizeof(*stage);
    const uintptr_t a = (uintptr_t)stage, b = (uintptr_t)codes;
    if ((a < b ? b - a : a - b) < bytes) return -1;
    for (size_t col = 0; col < outputs; ++col) {
        const int64_t correction = channel[col].blocks;
        if (correction >= INT64_MIN / 256 - (int64_t)INT32_MIN &&
            correction <= INT64_MAX / 256 - (int64_t)INT32_MAX) continue;
        for (size_t row = 0; row < rows; ++row) {
            const int64_t partial_block = partial[row * outputs + col];
            if ((correction > 0 && partial_block > INT64_MAX - correction) ||
                (correction < 0 && partial_block < INT64_MIN - correction)) return -1;
            const int64_t combined = partial_block + correction;
            if (combined > INT64_MAX / 256 || combined < INT64_MIN / 256) return -1;
        }
    }
    int status = -1;
    for (size_t row = 0; row < rows; ++row)
        for (size_t col = 0; col < outputs; ++col) {
            const size_t at = row * outputs + col;
            const int64_t blocks = (int64_t)partial[at] + channel[col].blocks;
            if (blocks < -(INT64_C(1) << 22) || blocks >= (INT64_C(1) << 22) ||
                !fixed_prefill_integer_requant(blocks, channel[col].integer_multiplier,
                                               out.offset, stage + at)) {
                const double value = (double)(blocks * 256) * channel[col].multiplier;
                const double recovered = floor(floor(value * 256.0 + 0.5) / 256.0 + 0.5) - out.offset;
                if (!isfinite(value) || !isfinite(recovered)) goto done;
                stage[at] = clamp_u16(recovered);
#ifdef FIXED_PREFILL_PROJECT_STATS
                ++project_fallback_count;
                ++project_requant_counters.total_codes;
                ++project_requant_counters.scalar_executed_lanes;
                ++project_requant_counters.exact_double_fallbacks;
#endif
            } else {
#ifdef FIXED_PREFILL_PROJECT_STATS
                ++project_fast_count;
                ++project_requant_counters.total_codes;
                ++project_requant_counters.scalar_executed_lanes;
#endif
            }
        }
    memcpy(codes, stage, bytes);
    status = 0;
done:
    return status;
}
#endif
#endif

int fixed_prefill_project_codes(const int64_t *sum, const int32_t *row_sum,
                                const float *weight_scale, size_t rows, size_t outputs,
                                struct fixed_encoding in, struct fixed_encoding out,
                                uint16_t *codes) {
    if (!sum || !row_sum || !weight_scale || !codes || !rows || !outputs || rows > SIZE_MAX / outputs ||
        !valid_u16_encoding(in) || !valid_u16_encoding(out)) return -1;
    const size_t count = rows * outputs;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PRECOMPUTE
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE
    FIXED_MEASURE_START(prepare_mark);
#endif
    if (outputs > SIZE_MAX / sizeof(struct fixed_prefill_project_channel) ||
        count > SIZE_MAX / sizeof(*codes)) return -1;
    struct fixed_prefill_project_channel *channel = malloc(outputs * sizeof(*channel));
    uint16_t *stage = malloc(count * sizeof(*stage));
    if (!channel || !stage) {
        free(stage);
        free(channel);
        return -1;
    }
    int status = -1;
    if (fixed_prefill_project_prepare(row_sum, weight_scale, outputs, in, out, channel)) goto done;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DETAIL_PROFILE
    FIXED_MEASURE_END(QKV_BIAS_WORK, prepare_mark);
#endif
    status = fixed_prefill_project_prepared(sum, rows, outputs, out, channel, stage, count, codes);
done:
    free(stage);
    free(channel);
    return status;
#else
    uint16_t ignored;
    for (size_t i = 0; i < count; ++i)
        if (project_one(sum[i], row_sum[i % outputs], weight_scale[i % outputs], in, out, &ignored)) return -1;
    for (size_t i = 0; i < count; ++i)
        if (project_one(sum[i], row_sum[i % outputs], weight_scale[i % outputs], in, out, &codes[i])) return -1;
    return 0;
#endif
}

struct add_parameters {
    int exponent, shift;
    int64_t a, b;
};

static int prepare_add(struct fixed_encoding a, struct fixed_encoding b, struct fixed_encoding out,
                       struct add_parameters *p) {
    const double ma = a.scale / out.scale, mb = b.scale / out.scale;
    if (!isfinite(ma) || !isfinite(mb) || !(ma > 0.0) || !(mb > 0.0)) return -1;
    frexp(ma > mb ? ma : mb, &p->exponent);
    p->shift = 15 - p->exponent;
    if (p->shift < -30 || p->shift > 60) return -1;
    const double ia = ldexp(ma, p->shift), ib = ldexp(mb, p->shift);
    if (!isfinite(ia) || !isfinite(ib) || ia > (double)INT64_MAX || ib > (double)INT64_MAX) return -1;
    p->a = llround(ia);
    p->b = llround(ib);
    if (p->a <= 0 || p->b <= 0 || p->a > INT64_MAX - p->b) return -1;
    return p->a + p->b <= INT64_MAX / 65535 ? 0 : -1;
}

static uint16_t add_code(uint16_t a, struct fixed_encoding ea, uint16_t b, struct fixed_encoding eb,
                         struct fixed_encoding out, const struct add_parameters *p) {
    const int64_t sum = ((int64_t)a + ea.offset) * p->a + ((int64_t)b + eb.offset) * p->b;
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_ADD_INTEGER
    if (p->shift >= 1 && p->shift <= 52 &&
        sum > -(INT64_C(1) << 52) && sum < (INT64_C(1) << 52)) {
        const int64_t code = ((sum + (INT64_C(1) << (p->shift - 1))) >> p->shift) - out.offset;
        return (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
    }
    if (p->shift == 0 && sum > -(INT64_C(1) << 52) && sum < (INT64_C(1) << 52)) {
        const int64_t code = sum - out.offset;
        return (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
    }
#endif
    const double rounded = floor(ldexp((double)sum, p->exponent - 15) + 0.5) - out.offset;
    return clamp_u16(rounded);
}

#ifdef DECODER_BLOCK_FIXED_T512_ROPE_MAP
#ifdef FIXED_PREFILL_ROPE_STATS
static uint64_t rope_cos_fast, rope_cos_fallback, rope_sin_fast, rope_sin_fallback;
void fixed_prefill_rope_stats_reset(void) {
    rope_cos_fast = rope_cos_fallback = rope_sin_fast = rope_sin_fallback = 0;
}
void fixed_prefill_rope_stats(uint64_t *cos_fast, uint64_t *cos_fallback,
                              uint64_t *sin_fast, uint64_t *sin_fallback) {
    *cos_fast = rope_cos_fast; *cos_fallback = rope_cos_fallback;
    *sin_fast = rope_sin_fast; *sin_fallback = rope_sin_fallback;
}
#if defined(DECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER) || defined(DECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER)
int fixed_prefill_rope_test_product(uint16_t left_code, uint16_t right_code,
                                    struct fixed_encoding left, struct fixed_encoding right,
                                    struct fixed_encoding out, uint16_t *result, int *fast) {
    if (!result || !fast || !valid_u16_encoding(left) || !valid_u16_encoding(right) ||
        !valid_u16_encoding(out)) return -1;
    *fast = mul_code_try(left_code, right_code, left, right, out,
                         mul_multiplier(left, right, out), result);
    if (!*fast) *result = node_code(code_real(left_code, left) * code_real(right_code, right), out);
    return 0;
}
#endif
#endif
int fixed_prefill_rope_map(struct fixed_encoding input, struct fixed_encoding swap,
                           struct fixed_encoding signed_value, uint16_t *map) {
    if (!map || !valid_u16_encoding(input) || !valid_u16_encoding(swap) ||
        !valid_u16_encoding(signed_value)) return -1;
    for (uint32_t i = 0; i < 65536; ++i) {
        const uint16_t swapped = node_code(code_real((uint16_t)i, input), swap);
        const double real = code_real(swapped, swap);
        map[i] = node_code(real * -1.0, signed_value);
        map[65536u + i] = node_code(real, signed_value);
    }
    return 0;
}
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_HVX
int fixed_prefill_rope_map_signs(struct fixed_encoding input, struct fixed_encoding swap,
                                 struct fixed_encoding signed_value,
                                 float sign_low, float sign_high, uint16_t *map) {
    if (!map || !valid_u16_encoding(input) || !valid_u16_encoding(swap) ||
        !valid_u16_encoding(signed_value) || !isfinite(sign_low) || !isfinite(sign_high)) return -1;
    for (uint32_t i = 0; i < 65536; ++i) {
        const uint16_t swapped = node_code(code_real((uint16_t)i, input), swap);
        const double real = code_real(swapped, swap);
        map[i] = node_code(real * (double)sign_low, signed_value);
        map[65536u + i] = node_code(real * (double)sign_high, signed_value);
    }
    return 0;
}
#endif
#endif

static inline uint16_t rope_output_code(uint16_t input_code, uint16_t swapped_input_code, size_t i,
                                        const uint16_t *cos, const uint16_t *sin,
                                        const float *sign, const struct fixed_rope_encodings *e,
                                        const uint16_t *map, float map_sign_low, float map_sign_high,
                                        const double *cos_real,
                                        const double *sin_real, const struct add_parameters *add,
                                        uint64_t cos_multiplier, uint64_t sin_multiplier) {
    uint16_t signed_code;
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_MAP
    if (map && sign[i] == map_sign_low)
        signed_code = map[swapped_input_code];
    else if (map && sign[i] == map_sign_high)
        signed_code = map[65536u + swapped_input_code];
    else
#else
    (void)map_sign_low;
    (void)map_sign_high;
#endif
    {
        const uint16_t swapped = node_code(code_real(swapped_input_code, e->input), e->swap);
        signed_code = node_code(code_real(swapped, e->swap) * sign[i], e->signed_value);
    }
#ifndef DECODER_BLOCK_FIXED_T512_ROPE_MAP
    (void)map;
    (void)cos_real;
    (void)sin_real;
#endif
#ifndef DECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER
    (void)cos_multiplier;
#endif
#ifndef DECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER
    (void)sin_multiplier;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_MAP
    const double cv = map ? cos_real[i] : code_real(cos[i], e->cos);
    const double sv = map ? sin_real[i] : code_real(sin[i], e->sin);
#else
    const double cv = code_real(cos[i], e->cos);
    const double sv = code_real(sin[i], e->sin);
#endif
    uint16_t by_cos, by_sin;
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER
    const int cos_fast = map && mul_code_try(input_code, cos[i], e->input, e->cos,
                                             e->by_cos, cos_multiplier, &by_cos);
#ifdef FIXED_PREFILL_ROPE_STATS
    if (map) { if (cos_fast) ++rope_cos_fast; else ++rope_cos_fallback; }
#endif
    if (!cos_fast)
#endif
        by_cos = node_code(code_real(input_code, e->input) * cv, e->by_cos);
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER
    const int sin_fast = map && mul_code_try(signed_code, sin[i], e->signed_value, e->sin,
                                             e->by_sin, sin_multiplier, &by_sin);
#ifdef FIXED_PREFILL_ROPE_STATS
    if (map) { if (sin_fast) ++rope_sin_fast; else ++rope_sin_fallback; }
#endif
    if (!sin_fast)
#endif
        by_sin = node_code(code_real(signed_code, e->signed_value) * sv, e->by_sin);
    return add_code(by_cos, e->by_cos, by_sin, e->by_sin, e->output, add);
}

#if (defined(DECODER_BLOCK_FIXED_T512_ROPE_HVX) || defined(DECODER_BLOCK_FIXED_T512_SWIGLU_HVX)) && \
    defined(__HVX__) && !defined(FIXED_PREFILL_ROPE_STATS) && !defined(FIXED_PREFILL_MUTATION) && \
    !(defined(DECODER_BLOCK_FIXED_T512_ROPE_NATIVE_QF32) && defined(DECODER_BLOCK_FIXED_T512_SWIGLU_OPT))
static __attribute__((noinline)) void rope_mul_hvx_32(
        const uint16_t *left_ptr, const uint16_t *right_ptr, int hi_half,
        const struct fixed_encoding *left_e, const struct fixed_encoding *right_e,
        const struct fixed_encoding *out_e, uint64_t mult, int32_t *out_u32) {
    HVX_Vector vl, vr;
    memcpy(&vl, left_ptr, sizeof vl);
    memcpy(&vr, right_ptr, sizeof vr);
    const HVX_VectorPair pl = Q6_Wuw_vunpack_Vuh(vl);
    const HVX_VectorPair pr = Q6_Wuw_vunpack_Vuh(vr);
    const HVX_Vector left_u32 = hi_half ? Q6_V_hi_W(pl) : Q6_V_lo_W(pl);
    const HVX_Vector right_u32 = hi_half ? Q6_V_hi_W(pr) : Q6_V_lo_W(pr);

    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector one = Q6_V_vsplat_R(1);
    const HVX_Vector limit30 = Q6_V_vsplat_R(1 << 30);
    const HVX_Vector bias = Q6_V_vsplat_R((int)UINT32_C(0x80000000));
    const HVX_Vector margin = Q6_V_vsplat_R(65536);
    const HVX_Vector max_code = Q6_V_vsplat_R(65535);
    const HVX_Vector dl = Q6_Vw_vadd_VwVw(left_u32, Q6_V_vsplat_R(left_e->offset));
    const HVX_Vector dr = Q6_Vw_vadd_VwVw(right_u32, Q6_V_vsplat_R(right_e->offset));
    const HVX_Vector abs_l = Q6_Vw_vabs_Vw(dl);
    const HVX_Vector abs_r = Q6_Vw_vabs_Vw(dr);
    const HVX_VectorPair ap = Q6_W_vmpye_VwVuh(abs_l, abs_r);
    const HVX_Vector abs_prod = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(ap), 16),
                                            Q6_Vw_vasl_VwR(Q6_V_hi_W(ap), 16));
    HVX_VectorPred good = Q6_Q_vcmp_gt_VuwVuw(limit30, abs_prod);
    const HVX_VectorPred neg = Q6_Q_vcmp_gt_VwVw(zero, Q6_V_vxor_VV(dl, dr));
    const HVX_Vector prod = Q6_V_vmux_QVV(neg, Q6_Vw_vsub_VwVw(zero, abs_prod), abs_prod);

    const HVX_Vector vm0 = Q6_V_vsplat_R((int)(mult & 65535));
    const HVX_Vector vm1 = Q6_V_vsplat_R((int)((mult >> 16) & 65535));
    const HVX_Vector vm2 = Q6_V_vsplat_R((int)((mult >> 32) & 65535));
    const HVX_VectorPair p0 = Q6_W_vmpye_VwVuh(prod, vm0);
    const HVX_VectorPair p1 = Q6_W_vmpye_VwVuh(prod, vm1);
    const HVX_Vector lo0 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p0), 16),
                                       Q6_Vw_vasl_VwR(Q6_V_hi_W(p0), 16));
    const HVX_Vector lo1 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p1), 16),
                                       Q6_Vw_vasl_VwR(Q6_V_hi_W(p1), 16));
    HVX_Vector low = Q6_Vw_vadd_VwVw(lo0, Q6_Vw_vasl_VwR(lo1, 16));
    HVX_Vector high = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_V_hi_W(p0), 16),
                                       Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_V_hi_W(p1), 16), 16));
    high = Q6_Vw_vadd_VwVw(high, Q6_Vuw_vlsr_VuwR(lo1, 16));
    high = Q6_Vw_vadd_VwVw(high, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(lo0, low), 1));
    high = Q6_Vw_vadd_VwVw(high, Q6_Vw_vmpyie_VwVuh(prod, vm2));
    const HVX_Vector unbiased = low;
    low = Q6_Vw_vadd_VwVw(low, bias);
    high = Q6_Vw_vadd_VwVw(high, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(unbiased, low), 1));
    const HVX_Vector error = Q6_Vw_vadd_VwVw(abs_prod, margin);
    good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(low, error));
    good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vsub_VwVw(zero, low), error));

    *(HVX_Vector *)out_u32 = Q6_Vw_vmin_VwVw(max_code,
        Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(high, Q6_V_vsplat_R(-out_e->offset))));
    HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(good), -1);
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
    bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
    if (Q6_R_vextract_VR(bad, 0)) {
        int32_t flags[32] __attribute__((aligned(128)));
        *(HVX_Vector *)flags = Q6_V_vmux_QVV(good, one, zero);
        const uint16_t *lp = left_ptr + (hi_half ? 32 : 0);
        const uint16_t *rp = right_ptr + (hi_half ? 32 : 0);
        for (size_t lane = 0; lane < 32; ++lane) {
            if (!flags[lane])
                out_u32[lane] = (int32_t)node_code(
                    code_real(lp[lane], *left_e) * code_real(rp[lane], *right_e), *out_e);
        }
    }
}
#endif

#if defined(DECODER_BLOCK_FIXED_T512_ROPE_HVX) && defined(__HVX__) && \
    !defined(FIXED_PREFILL_ROPE_STATS) && !defined(FIXED_PREFILL_MUTATION)
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_NATIVE_QF32
/* Explicit opt-in hardware-native HVX qf32 fused RoPE (no guard, no fallback, 0 helper calls). */
static __attribute__((noinline)) void rope_rows_hvx(
        const uint16_t *x, size_t rows, size_t heads,
        const uint16_t *cos, const uint16_t *sin,
        const struct fixed_rope_encodings *e, const uint16_t *map,
        const struct add_parameters *add, uint64_t cos_multiplier,
        uint64_t sin_multiplier, uint16_t *output) {
    (void)add; (void)cos_multiplier; (void)sin_multiplier;
    enum { DIM = 64, HALF = 32 };
    uint16_t signed_buf[DIM] __attribute__((aligned(128)));
    const float sc_cos = (float)((e->input.scale * e->cos.scale) / e->output.scale);
    const float sc_sin = (float)((e->signed_value.scale * e->sin.scale) / e->output.scale);
    const float lo_bc = (float)((e->by_cos.offset * e->by_cos.scale) / e->output.scale);
    const float hi_bc = (float)(((65535.0 + e->by_cos.offset) * e->by_cos.scale) / e->output.scale);
    const float lo_bs = (float)((e->by_sin.offset * e->by_sin.scale) / e->output.scale);
    const float hi_bs = (float)(((65535.0 + e->by_sin.offset) * e->by_sin.scale) / e->output.scale);
    const float sf_bias = (float)(-e->output.offset) + 0.5f;
    const float f_zero = 0.0f, f_max = 65535.0f;
    uint32_t bc_bits, bs_bits, bias_bits, zero_bits, max_bits;
    uint32_t lbc_bits, hbc_bits, lbs_bits, hbs_bits;
    memcpy(&bc_bits, &sc_cos, sizeof bc_bits);
    memcpy(&bs_bits, &sc_sin, sizeof bs_bits);
    memcpy(&lbc_bits, &lo_bc, sizeof lbc_bits);
    memcpy(&hbc_bits, &hi_bc, sizeof hbc_bits);
    memcpy(&lbs_bits, &lo_bs, sizeof lbs_bits);
    memcpy(&hbs_bits, &hi_bs, sizeof hbs_bits);
    memcpy(&bias_bits, &sf_bias, sizeof bias_bits);
    memcpy(&zero_bits, &f_zero, sizeof zero_bits);
    memcpy(&max_bits, &f_max, sizeof max_bits);
    const HVX_Vector v_sc_cos = Q6_V_vsplat_R((int)bc_bits);
    const HVX_Vector v_sc_sin = Q6_V_vsplat_R((int)bs_bits);
    const HVX_Vector v_lo_bc = Q6_V_vsplat_R((int)lbc_bits);
    const HVX_Vector v_hi_bc = Q6_V_vsplat_R((int)hbc_bits);
    const HVX_Vector v_lo_bs = Q6_V_vsplat_R((int)lbs_bits);
    const HVX_Vector v_hi_bs = Q6_V_vsplat_R((int)hbs_bits);
    const HVX_Vector v_bias = Q6_V_vsplat_R((int)bias_bits);
    const HVX_Vector v_zero_sf = Q6_V_vsplat_R((int)zero_bits);
    const HVX_Vector v_max_sf = Q6_V_vsplat_R((int)max_bits);
    const HVX_Vector off_x = Q6_V_vsplat_R(e->input.offset);
    const HVX_Vector off_c = Q6_V_vsplat_R(e->cos.offset);
    const HVX_Vector off_sx = Q6_V_vsplat_R(e->signed_value.offset);
    const HVX_Vector off_s = Q6_V_vsplat_R(e->sin.offset);
    for (size_t row = 0; row < rows; ++row) {
        HVX_Vector vc_raw, vs_raw;
        memcpy(&vc_raw, cos + row * DIM, sizeof vc_raw);
        memcpy(&vs_raw, sin + row * DIM, sizeof vs_raw);
        const HVX_VectorPair pc = Q6_Wuw_vunpack_Vuh(vc_raw);
        const HVX_VectorPair ps = Q6_Wuw_vunpack_Vuh(vs_raw);
        const HVX_Vector fc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(pc), off_c)), v_sc_cos));
        const HVX_Vector fc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(Q6_V_hi_W(pc), off_c)), v_sc_cos));
        const HVX_Vector fs0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(ps), off_s)), v_sc_sin));
        const HVX_Vector fs1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(Q6_V_hi_W(ps), off_s)), v_sc_sin));
        for (size_t head = 0; head < heads; ++head) {
            const size_t base = (row * heads + head) * DIM;
            const size_t output_base = e->output_layout == FIXED_ROPE_HEAD_MAJOR
                ? (head * rows + row) * DIM : base;
            const uint16_t *x_row = x + base;
            for (size_t i = 0; i < HALF; ++i) {
                signed_buf[i] = map[x_row[i + HALF]];
                signed_buf[i + HALF] = map[65536u + x_row[i]];
            }
            HVX_Vector vx_raw;
            memcpy(&vx_raw, x_row, sizeof vx_raw);
            const HVX_Vector vsx_raw = *(const HVX_Vector *)signed_buf;
            const HVX_VectorPair px = Q6_Wuw_vunpack_Vuh(vx_raw);
            const HVX_VectorPair psx = Q6_Wuw_vunpack_Vuh(vsx_raw);

            const HVX_Vector fx0 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(px), off_x));
            const HVX_Vector fsx0 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(psx), off_sx));
            const HVX_Vector mc0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(fx0, fc0)), v_lo_bc), v_hi_bc);
            const HVX_Vector ms0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(fsx0, fs0)), v_lo_bs), v_hi_bs);
            const HVX_Vector e0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vadd_VsfVsf(mc0, ms0), v_bias));
            const HVX_Vector o0 = Q6_Vw_equals_Vsf(
                Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(e0, v_zero_sf), v_max_sf));

            const HVX_Vector fx1 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(Q6_V_hi_W(px), off_x));
            const HVX_Vector fsx1 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(Q6_V_hi_W(psx), off_sx));
            const HVX_Vector mc1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(fx1, fc1)), v_lo_bc), v_hi_bc);
            const HVX_Vector ms1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(fsx1, fs1)), v_lo_bs), v_hi_bs);
            const HVX_Vector e1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vadd_VsfVsf(mc1, ms1), v_bias));
            const HVX_Vector o1 = Q6_Vw_equals_Vsf(
                Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(e1, v_zero_sf), v_max_sf));

            const HVX_Vector packed = Q6_Vuh_vpack_VwVw_sat(o1, o0);
            memcpy(output + output_base, &packed, sizeof packed);
        }
    }
}
#else
static __attribute__((noinline)) void rope_add_pack_hvx(
        const int32_t *cos_lo, const int32_t *sin_lo,
        const int32_t *cos_hi, const int32_t *sin_hi,
        const struct fixed_rope_encodings *e, const struct add_parameters *add,
        uint16_t *out_row) {
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector max_code = Q6_V_vsplat_R(65535);
    const HVX_Vector off_a = Q6_V_vsplat_R(e->by_cos.offset);
    const HVX_Vector off_b = Q6_V_vsplat_R(e->by_sin.offset);
    const HVX_Vector mult_a = Q6_V_vsplat_R((int)add->a);
    const HVX_Vector mult_b = Q6_V_vsplat_R((int)add->b);
    const HVX_Vector mask3 = Q6_V_vsplat_R(3);
    const HVX_Vector round_bias = Q6_V_vsplat_R(1 << (add->shift - 3));
    const HVX_Vector off_out = Q6_V_vsplat_R(-e->output.offset);
    const int rshift = add->shift - 2;

    const HVX_Vector pa0 = Q6_Vw_vmpyie_VwVuh(Q6_Vw_vadd_VwVw(*(const HVX_Vector *)cos_lo, off_a), mult_a);
    const HVX_Vector pb0 = Q6_Vw_vmpyie_VwVuh(Q6_Vw_vadd_VwVw(*(const HVX_Vector *)sin_lo, off_b), mult_b);
    const HVX_Vector h0 = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(pa0, 2), Q6_Vw_vasr_VwR(pb0, 2));
    const HVX_Vector r0 = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_vand_VV(pa0, mask3), Q6_V_vand_VV(pb0, mask3)), 2);
    const HVX_Vector q0 = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(h0, r0), round_bias), rshift);
    const HVX_Vector o0 = Q6_Vw_vmin_VwVw(max_code, Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(q0, off_out)));

    const HVX_Vector pa1 = Q6_Vw_vmpyie_VwVuh(Q6_Vw_vadd_VwVw(*(const HVX_Vector *)cos_hi, off_a), mult_a);
    const HVX_Vector pb1 = Q6_Vw_vmpyie_VwVuh(Q6_Vw_vadd_VwVw(*(const HVX_Vector *)sin_hi, off_b), mult_b);
    const HVX_Vector h1 = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(pa1, 2), Q6_Vw_vasr_VwR(pb1, 2));
    const HVX_Vector r1 = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_vand_VV(pa1, mask3), Q6_V_vand_VV(pb1, mask3)), 2);
    const HVX_Vector q1 = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(h1, r1), round_bias), rshift);
    const HVX_Vector o1 = Q6_Vw_vmin_VwVw(max_code, Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(q1, off_out)));

    const HVX_Vector packed = Q6_Vuh_vpack_VwVw_sat(o1, o0);
    memcpy(out_row, &packed, sizeof packed);
}

static __attribute__((noinline)) void rope_rows_hvx(
        const uint16_t *x, size_t rows, size_t heads,
        const uint16_t *cos, const uint16_t *sin,
        const struct fixed_rope_encodings *e, const uint16_t *map,
        const struct add_parameters *add, uint64_t cos_multiplier,
        uint64_t sin_multiplier, uint16_t *output) {
    enum { DIM = 64, HALF = 32 };
    uint16_t signed_buf[DIM] __attribute__((aligned(128)));
    int32_t cos_lo[HALF] __attribute__((aligned(128)));
    int32_t sin_lo[HALF] __attribute__((aligned(128)));
    int32_t cos_hi[HALF] __attribute__((aligned(128)));
    int32_t sin_hi[HALF] __attribute__((aligned(128)));
    for (size_t row = 0; row < rows; ++row) {
        const uint16_t *cos_row = cos + row * DIM;
        const uint16_t *sin_row = sin + row * DIM;
        for (size_t head = 0; head < heads; ++head) {
            const size_t base = (row * heads + head) * DIM;
            const size_t output_base = e->output_layout == FIXED_ROPE_HEAD_MAJOR
                ? (head * rows + row) * DIM : base;
            const uint16_t *x_row = x + base;
            for (size_t i = 0; i < HALF; ++i) {
                signed_buf[i] = map[x_row[i + HALF]];
                signed_buf[i + HALF] = map[65536u + x_row[i]];
            }
            rope_mul_hvx_32(x_row, cos_row, 0, &e->input, &e->cos, &e->by_cos, cos_multiplier, cos_lo);
            rope_mul_hvx_32(signed_buf, sin_row, 0, &e->signed_value, &e->sin, &e->by_sin, sin_multiplier, sin_lo);
            rope_mul_hvx_32(x_row, cos_row, 1, &e->input, &e->cos, &e->by_cos, cos_multiplier, cos_hi);
            rope_mul_hvx_32(signed_buf, sin_row, 1, &e->signed_value, &e->sin, &e->by_sin, sin_multiplier, sin_hi);
            rope_add_pack_hvx(cos_lo, sin_lo, cos_hi, sin_hi, e, add, output + output_base);
        }
    }
}
#endif
#endif

static int rope_rows(const uint16_t *x, size_t rows, size_t heads,
                     const uint16_t *cos, const uint16_t *sin,
                     const float *sign, const struct fixed_rope_encodings *e,
                     const uint16_t *map, float map_sign_low, float map_sign_high, uint16_t *output) {
    enum { DIM = 64, HALF = 32 };
    if (!x || !cos || !sin || !sign || !e || !output || !rows || !heads ||
        heads > SIZE_MAX / DIM || rows > SIZE_MAX / (heads * DIM) ||
        (e->output_layout != FIXED_ROPE_ROW_MAJOR && e->output_layout != FIXED_ROPE_HEAD_MAJOR)) return -1;
    const struct fixed_encoding encodings[] = {
        e->input, e->swap, e->signed_value, e->cos, e->sin, e->by_cos, e->by_sin, e->output};
    for (size_t i = 0; i < sizeof encodings / sizeof encodings[0]; ++i)
        if (!valid_u16_encoding(encodings[i])) return -1;
    for (size_t i = 0; i < DIM; ++i)
        if (!isfinite(sign[i])) return -1;
    struct add_parameters add;
    if (prepare_add(e->by_cos, e->by_sin, e->output, &add)) return -1;
    if (output == x && e->output_layout != FIXED_ROPE_ROW_MAJOR) return -1;
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_COS_INTEGER
    const uint64_t cos_multiplier = mul_multiplier(e->input, e->cos, e->by_cos);
#else
    const uint64_t cos_multiplier = 0;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_SIN_INTEGER
    const uint64_t sin_multiplier = mul_multiplier(e->signed_value, e->sin, e->by_sin);
#else
    const uint64_t sin_multiplier = 0;
#endif
#if defined(DECODER_BLOCK_FIXED_T512_ROPE_HVX) && defined(__HVX__) && \
    !defined(FIXED_PREFILL_ROPE_STATS) && !defined(FIXED_PREFILL_MUTATION)
    int hvx_eligible = map != NULL && cos_multiplier != 0 && sin_multiplier != 0 &&
                       add.shift >= 3 && add.shift <= 30 &&
                       add.a >= 0 && add.a <= 32768 && add.b >= 0 && add.b <= 32768;
    for (size_t i = 0; hvx_eligible && i < HALF; ++i)
        if (sign[i] != map_sign_low || sign[i + HALF] != map_sign_high) hvx_eligible = 0;
    if (hvx_eligible) {
        rope_rows_hvx(x, rows, heads, cos, sin, e, map, &add,
                      cos_multiplier, sin_multiplier, output);
        return 0;
    }
#endif

    for (size_t row = 0; row < rows; ++row) {
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_MAP
        double cos_real[DIM], sin_real[DIM];
        if (map)
            for (size_t i = 0; i < DIM; ++i) {
                cos_real[i] = code_real(cos[row * DIM + i], e->cos);
                sin_real[i] = code_real(sin[row * DIM + i], e->sin);
            }
#else
        (void)map;
        const double *cos_real = NULL, *sin_real = NULL;
#endif
        for (size_t head = 0; head < heads; ++head) {
            const size_t base = (row * heads + head) * DIM;
            if (output == x) {
                for (size_t i = 0; i < HALF; ++i) {
                    const uint16_t low = x[base + i];
                    const uint16_t high = x[base + i + HALF];
                    output[base + i] = rope_output_code(low, high, i, cos + row * DIM,
                        sin + row * DIM, sign, e, map, map_sign_low, map_sign_high, cos_real, sin_real, &add,
                        cos_multiplier, sin_multiplier);
                    output[base + i + HALF] = rope_output_code(high, low, i + HALF,
                        cos + row * DIM, sin + row * DIM, sign, e, map, map_sign_low, map_sign_high, cos_real,
                        sin_real, &add, cos_multiplier, sin_multiplier);
                }
                continue;
            }
#if defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 4
            const size_t output_base = base;
#elif defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 5
            const size_t output_base = (head * rows + row) * DIM;
#else
            const size_t output_base = e->output_layout == FIXED_ROPE_HEAD_MAJOR
                ? (head * rows + row) * DIM : base;
#endif
            for (size_t i = 0; i < DIM; ++i) {
                const size_t swapped_i = i < HALF ? i + HALF : i - HALF;
                output[output_base + i] = rope_output_code(x[base + i], x[base + swapped_i], i,
                    cos + row * DIM, sin + row * DIM, sign, e, map, map_sign_low, map_sign_high, cos_real, sin_real,
                    &add, cos_multiplier, sin_multiplier);
            }
        }
    }
    return 0;
}

int fixed_prefill_rope_rows(const uint16_t *x, size_t rows, size_t heads,
                            const uint16_t *cos, const uint16_t *sin,
                            const float *sign, const struct fixed_rope_encodings *e,
                            uint16_t *output) {
    return rope_rows(x, rows, heads, cos, sin, sign, e, NULL, -1.0f, 1.0f, output);
}

#ifdef DECODER_BLOCK_FIXED_T512_ROPE_MAP
int fixed_prefill_rope_rows_mapped(const uint16_t *x, size_t rows, size_t heads,
                                   const uint16_t *cos, const uint16_t *sin,
                                   const float *sign, const struct fixed_rope_encodings *e,
                                   const uint16_t *map, uint16_t *output) {
    if (!map) return -1;
    return rope_rows(x, rows, heads, cos, sin, sign, e, map, -1.0f, 1.0f, output);
}
#ifdef DECODER_BLOCK_FIXED_T512_ROPE_HVX
int fixed_prefill_rope_rows_mapped_signs(const uint16_t *x, size_t rows, size_t heads,
                                         const uint16_t *cos, const uint16_t *sin,
                                         const float *sign, const struct fixed_rope_encodings *e,
                                         const uint16_t *map, float sign_low, float sign_high,
                                         uint16_t *output) {
    if (!map || !isfinite(sign_low) || !isfinite(sign_high)) return -1;
    return rope_rows(x, rows, heads, cos, sin, sign, e, map, sign_low, sign_high, output);
}
#endif
#endif

static int valid_narrow_pair(struct fixed_encoding in, struct fixed_encoding out) {
    const int64_t low = out.offset, high = (int64_t)255 + out.offset;
    const int64_t magnitude = -low > high ? -low : high;
    return valid_u16_encoding(in) && isfinite(out.scale) && out.scale > 0.0 && out.offset <= 0 && out.offset >= -255 &&
           isfinite(out.scale * (double)magnitude) && fabs(out.scale / in.scale - 256.0) < 1e-4;
}

static uint8_t narrow_code(uint16_t input, struct fixed_encoding in, struct fixed_encoding out) {
    const int32_t correction = in.offset - 256 * out.offset;
#if defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 2
    const int32_t bias = 128;
#else
    const int32_t bias = 128 + (correction & 1);
#endif
    const int32_t code = ((int32_t)input + correction + bias) >> 8;
    return (uint8_t)(code < 0 ? 0 : code > 255 ? 255 : code);
}

int fixed_prefill_narrow_kv_rows(const uint16_t *k, const uint16_t *v, size_t rows,
                                 struct fixed_encoding k16, struct fixed_encoding k8,
                                 struct fixed_encoding v16, struct fixed_encoding v8,
                                 uint8_t *k_codes, uint8_t *v_codes) {
    enum { KV_WIDTH = 128 };
    if (!k || !v || !k_codes || !v_codes || !rows || rows > SIZE_MAX / KV_WIDTH ||
        !valid_narrow_pair(k16, k8) || !valid_narrow_pair(v16, v8)) return -1;
#ifdef __HVX__
    if (!(((uintptr_t)k | (uintptr_t)v | (uintptr_t)k_codes | (uintptr_t)v_codes) & 127)) {
        const int32_t k_corr = k16.offset - 256 * k8.offset;
        const int32_t v_corr = v16.offset - 256 * v8.offset;
#if defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 2
        const int32_t k_bias = 128, v_bias = 128;
#else
        const int32_t k_bias = 128 + (k_corr & 1), v_bias = 128 + (v_corr & 1);
#endif
        const HVX_Vector vk_add = Q6_V_vsplat_R(k_corr + k_bias);
        const HVX_Vector vv_add = Q6_V_vsplat_R(v_corr + v_bias);
        const HVX_Vector *const kv = (const HVX_Vector *)k;
        const HVX_Vector *const vv = (const HVX_Vector *)v;
        HVX_Vector *const ko = (HVX_Vector *)k_codes;
        HVX_Vector *const vo = (HVX_Vector *)v_codes;
        for (size_t row = 0; row < rows; ++row) {
            const HVX_VectorPair kp0 = Q6_Wuw_vunpack_Vuh(kv[2 * row]);
            const HVX_VectorPair kp1 = Q6_Wuw_vunpack_Vuh(kv[2 * row + 1]);
            const HVX_Vector kh0 = Q6_Vh_vpack_VwVw_sat(
                Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_hi_W(kp0), vk_add), 8),
                Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_lo_W(kp0), vk_add), 8));
            const HVX_Vector kh1 = Q6_Vh_vpack_VwVw_sat(
                Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_hi_W(kp1), vk_add), 8),
                Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_lo_W(kp1), vk_add), 8));
            ko[row] = Q6_Vub_vpack_VhVh_sat(kh1, kh0);

            const HVX_VectorPair vp0 = Q6_Wuw_vunpack_Vuh(vv[2 * row]);
            const HVX_VectorPair vp1 = Q6_Wuw_vunpack_Vuh(vv[2 * row + 1]);
            const HVX_Vector vh0 = Q6_Vh_vpack_VwVw_sat(
                Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_hi_W(vp0), vv_add), 8),
                Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_lo_W(vp0), vv_add), 8));
            const HVX_Vector vh1 = Q6_Vh_vpack_VwVw_sat(
                Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_hi_W(vp1), vv_add), 8),
                Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(Q6_V_lo_W(vp1), vv_add), 8));
            vo[row] = Q6_Vub_vpack_VhVh_sat(vh1, vh0);
        }
        return 0;
    }
#endif
    const size_t count = rows * KV_WIDTH;
    for (size_t i = 0; i < count; ++i) {
        k_codes[i] = narrow_code(k[i], k16, k8);
        v_codes[i] = narrow_code(v[i], v16, v8);
    }
    return 0;
}

int fixed_prefill_silu_table(struct fixed_encoding gate, struct fixed_encoding sigmoid,
                             struct fixed_encoding silu, uint16_t *table, size_t entries) {
    if (!table || entries != 65536 || !valid_u16_encoding(gate) || !valid_u16_encoding(sigmoid) ||
        !valid_u16_encoding(silu)) return -1;
    for (uint32_t code = 0; code < 65536; ++code) {
        const double gate_real = gate.scale * ((int64_t)code + gate.offset);
#if defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 3
        const double sigmoid_real = 1.0f / (1.0f + expf((float)-gate_real));
#else
        const double sigmoid_real = 1.0 / (1.0 + exp(-gate_real));
#endif
        const uint16_t sigmoid_code = node_code(sigmoid_real, sigmoid);
        const double decoded_sigmoid = sigmoid.scale * ((int64_t)sigmoid_code + sigmoid.offset);
#if defined(FIXED_PREFILL_MUTATION) && FIXED_PREFILL_MUTATION == 3
        table[code] = node_code((double)((float)gate_real * (float)decoded_sigmoid), silu);
#else
        table[code] = node_code(gate_real * decoded_sigmoid, silu);
#endif
    }
    return 0;
}

int fixed_prefill_swiglu_codes(const uint16_t *gate, const uint16_t *up, size_t count,
                               const uint16_t *table, struct fixed_encoding silu,
                               struct fixed_encoding up_encoding, struct fixed_encoding out,
                               uint16_t *product) {
    if (!gate || !up || !table || !product || !count || count > SIZE_MAX / sizeof *product ||
        !valid_u16_encoding(silu) ||
        !valid_u16_encoding(up_encoding) || !valid_u16_encoding(out)) return -1;
    for (size_t i = 0; i < count; ++i) {
        const double silu_real = silu.scale * ((int64_t)table[gate[i]] + silu.offset);
        const double up_real = up_encoding.scale * ((int64_t)up[i] + up_encoding.offset);
        product[i] = node_code(silu_real * up_real, out);
    }
    return 0;
}

#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER
#if !defined(DECODER_BLOCK_FIXED_T512_SWIGLU_NATIVE_INT) || !defined(__HVX__)
#ifdef FIXED_PREFILL_SWIGLU_STATS
static uint64_t swiglu_fast_count, swiglu_fallback_count;
void fixed_prefill_swiglu_stats_reset(void) { swiglu_fast_count = swiglu_fallback_count = 0; }
void fixed_prefill_swiglu_stats(uint64_t *fast, uint64_t *fallback) {
    *fast = swiglu_fast_count;
    *fallback = swiglu_fallback_count;
}
#endif

static uint16_t swiglu_code(uint16_t s, uint16_t u, struct fixed_encoding silu,
                            struct fixed_encoding up, struct fixed_encoding out, uint64_t multiplier) {
    uint16_t result;
    if (mul_code_try(s, u, silu, up, out, multiplier, &result)) {
#ifdef FIXED_PREFILL_SWIGLU_STATS
        ++swiglu_fast_count;
#endif
        return result;
    }
#ifdef FIXED_PREFILL_SWIGLU_STATS
    ++swiglu_fallback_count;
#endif
    const double silu_real = silu.scale * ((int64_t)s + silu.offset);
    const double up_real = up.scale * ((int64_t)u + up.offset);
    return node_code(silu_real * up_real, out);
}
#if defined(DECODER_BLOCK_FIXED_T512_SWIGLU_OPT) && defined(DECODER_BLOCK_FIXED_T512_SWIGLU_HVX) && \
    defined(__HVX__) && !defined(FIXED_PREFILL_SWIGLU_STATS) && !defined(FIXED_PREFILL_ROPE_STATS) && \
    !defined(FIXED_PREFILL_MUTATION) && !defined(DECODER_BLOCK_FIXED_T512_SWIGLU_NATIVE_INT)
static __attribute__((noinline)) void swiglu_fallback_32(
        const uint16_t *silu_ptr, const uint16_t *up_ptr,
        const struct fixed_encoding *silu, const struct fixed_encoding *up_e,
        const struct fixed_encoding *out, uint64_t mult,
        const int32_t *flags, uint16_t *dst) {
    for (size_t lane = 0; lane < 32; ++lane)
        if (!flags[lane])
            dst[lane] = swiglu_code(silu_ptr[lane], up_ptr[lane], *silu, *up_e, *out, mult);
}
#endif
#endif
#endif

#if defined(DECODER_BLOCK_FIXED_T512_SWIGLU_LUT8) || \
    defined(DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE)
#if !defined(DECODER_BLOCK_FIXED_T512_SWIGLU_OPT) || \
    !defined(DECODER_BLOCK_FIXED_T512_SWIGLU_HVX) || \
    !defined(DECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER) || \
    defined(FIXED_PREFILL_SWIGLU_STATS) || defined(FIXED_PREFILL_ROPE_STATS) || \
    defined(FIXED_PREFILL_MUTATION)
#error "SwiGLU LUT experiments require OPT, HVX and INTEGER without path-disabling instrumentation"
#endif
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
/* Main supplies a monotonic clock and worker-local aggregation. Units are
 * those of the clock hook, not implicitly cycles or wall time. */
extern uint64_t fixed_prefill_swiglu_lut_now(void);
extern void fixed_prefill_swiglu_lut_record(uint64_t lookup, uint64_t math,
    uint64_t fallback, uint64_t samples, uint64_t rejected_blocks);
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT8
/* Exact full-table lookup; private 64-lane destination, little-endian target.
 * Eight independent reads expose scheduling freedom without speculative access. */
static inline void swiglu_lut8_64(const uint16_t *g, const uint16_t *table,
                                 uint16_t *dst) {
    for (size_t lane = 0; lane < 64; lane += 8) {
        const uint64_t p0 = (uint64_t)table[g[lane]] |
            ((uint64_t)table[g[lane + 1]] << 16) |
            ((uint64_t)table[g[lane + 2]] << 32) |
            ((uint64_t)table[g[lane + 3]] << 48);
        const uint64_t p1 = (uint64_t)table[g[lane + 4]] |
            ((uint64_t)table[g[lane + 5]] << 16) |
            ((uint64_t)table[g[lane + 6]] << 32) |
            ((uint64_t)table[g[lane + 7]] << 48);
        memcpy(dst + lane, &p0, sizeof p0);
        memcpy(dst + lane + 4, &p1, sizeof p1);
    }
}
#endif

#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT
#if !defined(DECODER_BLOCK_FIXED_T512_SWIGLU_OPT) || !defined(DECODER_BLOCK_FIXED_T512_SWIGLU_HVX) || \
    !defined(DECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER) || !defined(DECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL)
#error "DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT requires OPT, HVX, INTEGER, and PARALLEL"
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT8
#error "DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT cannot be combined with LUT8"
#endif
#endif

static int swiglu_hvx_impl(const uint16_t *gate, const uint16_t *up, size_t count,
                           const uint16_t *table, struct fixed_encoding silu,
                           struct fixed_encoding up_encoding, struct fixed_encoding out,
                           uint16_t *product, uint16_t *vtcm_scratch) {
    (void)vtcm_scratch;
    if (!gate || !up || !table || !product || !count || count > SIZE_MAX / sizeof *product ||
        !valid_u16_encoding(silu) || !valid_u16_encoding(up_encoding) || !valid_u16_encoding(out))
        return -1;
#if defined(DECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER) && !(defined(DECODER_BLOCK_FIXED_T512_SWIGLU_NATIVE_INT) && defined(__HVX__))
    const uint64_t multiplier = mul_multiplier(silu, up_encoding, out);
#endif
#ifdef __hexagon__
    if (((uintptr_t)gate | (uintptr_t)up | (uintptr_t)table | (uintptr_t)product |
         (uintptr_t)vtcm_scratch) & 127) return -1;
#if defined(DECODER_BLOCK_FIXED_T512_SWIGLU_NATIVE_INT) && defined(DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT) && \
    defined(__HVX__) && !defined(FIXED_PREFILL_SWIGLU_STATS) && !defined(FIXED_PREFILL_ROPE_STATS) && \
    !defined(FIXED_PREFILL_MUTATION)
    {
        /* Explicit opt-in hardware-native HVX qf32 contract (no guard, no fallback, <= 1 ULP vs fp64). */
        const float sf_scale = (float)((silu.scale * up_encoding.scale) / out.scale);
        const float sf_bias = (float)(-out.offset) + 0.5f;
        const float f_zero = 0.0f, f_max = 65535.0f;
        uint32_t scale_bits, bias_bits, zero_bits, max_bits;
        memcpy(&scale_bits, &sf_scale, sizeof scale_bits);
        memcpy(&bias_bits, &sf_bias, sizeof bias_bits);
        memcpy(&zero_bits, &f_zero, sizeof zero_bits);
        memcpy(&max_bits, &f_max, sizeof max_bits);
        const HVX_Vector v_scale = Q6_V_vsplat_R((int)scale_bits);
        const HVX_Vector v_bias = Q6_V_vsplat_R((int)bias_bits);
        const HVX_Vector v_zero_sf = Q6_V_vsplat_R((int)zero_bits);
        const HVX_Vector v_max_sf = Q6_V_vsplat_R((int)max_bits);
        const HVX_Vector off_l = Q6_V_vsplat_R(silu.offset);
        const HVX_Vector off_r = Q6_V_vsplat_R(up_encoding.offset);
        size_t begin = 0;
        if (vtcm_scratch) {
            HVX_Vector *const vdst = (HVX_Vector *)vtcm_scratch;
            const int table_base = (int)(uintptr_t)table;
            for (; begin + 64 <= count; begin += 64) {
                const HVX_Vector vg = *(const HVX_Vector *)(gate + begin);
                const HVX_VectorPair p_idx = Q6_Wuw_vunpack_Vuh(vg);
                const HVX_VectorPair p_off = Q6_W_vcombine_VV(
                    Q6_Vw_vasl_VwR(Q6_V_hi_W(p_idx), 1),
                    Q6_Vw_vasl_VwR(Q6_V_lo_W(p_idx), 1));
                Q6_vgather_ARMWw(vdst, table_base, 65536 * 2 - 1, p_off);
                const HVX_Vector vl = Q6_Vh_vdeal_Vh(*vdst);
                const HVX_Vector vr = *(const HVX_Vector *)(up + begin);
                const HVX_VectorPair pl = Q6_Wuw_vunpack_Vuh(vl);
                const HVX_VectorPair pr = Q6_Wuw_vunpack_Vuh(vr);

                const HVX_Vector fl0 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(pl), off_l));
                const HVX_Vector fr0 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(Q6_V_lo_W(pr), off_r));
                const HVX_Vector p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(fl0, fr0));
                const HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p0, v_scale));
                const HVX_Vector e0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s0, v_bias));
                const HVX_Vector r0 = Q6_Vw_equals_Vsf(
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(e0, v_zero_sf), v_max_sf));

                const HVX_Vector fl1 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(Q6_V_hi_W(pl), off_l));
                const HVX_Vector fr1 = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(Q6_V_hi_W(pr), off_r));
                const HVX_Vector p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(fl1, fr1));
                const HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p1, v_scale));
                const HVX_Vector e1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s1, v_bias));
                const HVX_Vector r1 = Q6_Vw_equals_Vsf(
                    Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(e1, v_zero_sf), v_max_sf));

                *(HVX_Vector *)(product + begin) = Q6_Vuh_vpack_VwVw_sat(r1, r0);
            }
        }
        for (; begin < count; ++begin) {
            const float fl = (float)((int32_t)table[gate[begin]] + silu.offset);
            const float fr = (float)((int32_t)up[begin] + up_encoding.offset);
            float e = (fl * fr) * sf_scale + sf_bias;
            if (e < 0.0f) e = 0.0f;
            if (e > 65535.0f) e = 65535.0f;
            product[begin] = (uint16_t)(int32_t)e;
        }
        return 0;
    }
#elif defined(DECODER_BLOCK_FIXED_T512_SWIGLU_HVX) && defined(DECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER) && \
    defined(__HVX__) && !defined(FIXED_PREFILL_SWIGLU_STATS) && !defined(FIXED_PREFILL_ROPE_STATS) && \
    !defined(FIXED_PREFILL_MUTATION)
    if (multiplier) {
        size_t begin = 0;
        uint16_t silu_lanes[64] __attribute__((aligned(128)));
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_OPT
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
        uint64_t lookup_ticks = 0, math_ticks = 0, fallback_ticks = 0;
        uint64_t samples = 0, rejected_blocks = 0;
#endif
        const HVX_Vector zero = Q6_V_vzero();
        const HVX_Vector one = Q6_V_vsplat_R(1);
        const HVX_Vector limit30 = Q6_V_vsplat_R(1 << 30);
        const HVX_Vector bias = Q6_V_vsplat_R((int)UINT32_C(0x80000000));
        const HVX_Vector margin = Q6_V_vsplat_R(65536);
        const HVX_Vector max_code = Q6_V_vsplat_R(65535);
        const HVX_Vector off_l = Q6_V_vsplat_R(silu.offset);
        const HVX_Vector off_r = Q6_V_vsplat_R(up_encoding.offset);
        const HVX_Vector off_o = Q6_V_vsplat_R(-out.offset);
        const HVX_Vector vm0 = Q6_V_vsplat_R((int)(multiplier & 65535));
        const HVX_Vector vm1 = Q6_V_vsplat_R((int)((multiplier >> 16) & 65535));
        const HVX_Vector vm2 = Q6_V_vsplat_R((int)((multiplier >> 32) & 65535));
        for (; begin + 64 <= count; begin += 64) {
            const uint16_t *const g = gate + begin;
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
            const int sampled = (begin & 4095u) == 0;
            uint64_t stamp = sampled ? fixed_prefill_swiglu_lut_now() : 0;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT8
            swiglu_lut8_64(g, table, silu_lanes);
            const HVX_Vector vl = *(const HVX_Vector *)silu_lanes;
#elif defined(DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT)
            HVX_Vector vl;
            if (vtcm_scratch) {
                const HVX_Vector vg = *(const HVX_Vector *)g;
                const HVX_VectorPair p_idx = Q6_Wuw_vunpack_Vuh(vg);
                const HVX_VectorPair p_off = Q6_W_vcombine_VV(
                    Q6_Vw_vasl_VwR(Q6_V_hi_W(p_idx), 1),
                    Q6_Vw_vasl_VwR(Q6_V_lo_W(p_idx), 1));
                HVX_Vector *const vdst = (HVX_Vector *)vtcm_scratch;
                Q6_vgather_ARMWw(vdst, (int)(uintptr_t)table, 65536 * 2 - 1, p_off);
                vl = Q6_Vh_vdeal_Vh(*vdst);
            } else {
                for (size_t lane = 0; lane < 64; lane += 4) {
                    const uint32_t p0 = (uint32_t)table[g[lane]] | ((uint32_t)table[g[lane + 1]] << 16);
                    const uint32_t p1 = (uint32_t)table[g[lane + 2]] | ((uint32_t)table[g[lane + 3]] << 16);
                    memcpy(silu_lanes + lane, &p0, sizeof p0);
                    memcpy(silu_lanes + lane + 2, &p1, sizeof p1);
                }
                vl = *(const HVX_Vector *)silu_lanes;
            }
#else
            for (size_t lane = 0; lane < 64; lane += 4) {
                const uint32_t p0 = (uint32_t)table[g[lane]] | ((uint32_t)table[g[lane + 1]] << 16);
                const uint32_t p1 = (uint32_t)table[g[lane + 2]] | ((uint32_t)table[g[lane + 3]] << 16);
                memcpy(silu_lanes + lane, &p0, sizeof p0);
                memcpy(silu_lanes + lane + 2, &p1, sizeof p1);
            }
            const HVX_Vector vl = *(const HVX_Vector *)silu_lanes;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
            if (sampled) {
                const uint64_t now = fixed_prefill_swiglu_lut_now();
                lookup_ticks += now - stamp;
                stamp = now;
                ++samples;
            }
#endif
            const HVX_Vector vr = *(const HVX_Vector *)(up + begin);
            const HVX_VectorPair pl = Q6_Wuw_vunpack_Vuh(vl);
            const HVX_VectorPair pr = Q6_Wuw_vunpack_Vuh(vr);

            const HVX_Vector dl0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(pl), off_l);
            const HVX_Vector dr0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(pr), off_r);
            const HVX_VectorPair ap0 = Q6_W_vmpye_VwVuh(Q6_Vw_vabs_Vw(dl0), Q6_Vw_vabs_Vw(dr0));
            const HVX_Vector abs_p0 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(ap0), 16),
                                                  Q6_Vw_vasl_VwR(Q6_V_hi_W(ap0), 16));
            HVX_VectorPred good0 = Q6_Q_vcmp_gt_VuwVuw(limit30, abs_p0);
            const HVX_Vector p0v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(zero, Q6_V_vxor_VV(dl0, dr0)),
                                                 Q6_Vw_vsub_VwVw(zero, abs_p0), abs_p0);
            const HVX_VectorPair m00 = Q6_W_vmpye_VwVuh(p0v, vm0);
            const HVX_VectorPair m01 = Q6_W_vmpye_VwVuh(p0v, vm1);
            const HVX_Vector lo00 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(m00), 16),
                                                Q6_Vw_vasl_VwR(Q6_V_hi_W(m00), 16));
            const HVX_Vector lo01 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(m01), 16),
                                                Q6_Vw_vasl_VwR(Q6_V_hi_W(m01), 16));
            HVX_Vector low0 = Q6_Vw_vadd_VwVw(lo00, Q6_Vw_vasl_VwR(lo01, 16));
            HVX_Vector high0 = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_V_hi_W(m00), 16),
                                               Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_V_hi_W(m01), 16), 16));
            high0 = Q6_Vw_vadd_VwVw(high0, Q6_Vuw_vlsr_VuwR(lo01, 16));
            high0 = Q6_Vw_vadd_VwVw(high0, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(lo00, low0), 1));
            high0 = Q6_Vw_vadd_VwVw(high0, Q6_Vw_vmpyie_VwVuh(p0v, vm2));
            const HVX_Vector unb0 = low0;
            low0 = Q6_Vw_vadd_VwVw(low0, bias);
            high0 = Q6_Vw_vadd_VwVw(high0, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(unb0, low0), 1));
            const HVX_Vector err0 = Q6_Vw_vadd_VwVw(abs_p0, margin);
            good0 = Q6_Q_and_QQ(good0, Q6_Q_vcmp_gt_VuwVuw(low0, err0));
            good0 = Q6_Q_and_QQ(good0, Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vsub_VwVw(zero, low0), err0));
            const HVX_Vector res0 = Q6_Vw_vmin_VwVw(max_code, Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(high0, off_o)));

            const HVX_Vector dl1 = Q6_Vw_vadd_VwVw(Q6_V_hi_W(pl), off_l);
            const HVX_Vector dr1 = Q6_Vw_vadd_VwVw(Q6_V_hi_W(pr), off_r);
            const HVX_VectorPair ap1 = Q6_W_vmpye_VwVuh(Q6_Vw_vabs_Vw(dl1), Q6_Vw_vabs_Vw(dr1));
            const HVX_Vector abs_p1 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(ap1), 16),
                                                  Q6_Vw_vasl_VwR(Q6_V_hi_W(ap1), 16));
            HVX_VectorPred good1 = Q6_Q_vcmp_gt_VuwVuw(limit30, abs_p1);
            const HVX_Vector p1v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(zero, Q6_V_vxor_VV(dl1, dr1)),
                                                 Q6_Vw_vsub_VwVw(zero, abs_p1), abs_p1);
            const HVX_VectorPair m10 = Q6_W_vmpye_VwVuh(p1v, vm0);
            const HVX_VectorPair m11 = Q6_W_vmpye_VwVuh(p1v, vm1);
            const HVX_Vector lo10 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(m10), 16),
                                                Q6_Vw_vasl_VwR(Q6_V_hi_W(m10), 16));
            const HVX_Vector lo11 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(m11), 16),
                                                Q6_Vw_vasl_VwR(Q6_V_hi_W(m11), 16));
            HVX_Vector low1 = Q6_Vw_vadd_VwVw(lo10, Q6_Vw_vasl_VwR(lo11, 16));
            HVX_Vector high1 = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_V_hi_W(m10), 16),
                                               Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_V_hi_W(m11), 16), 16));
            high1 = Q6_Vw_vadd_VwVw(high1, Q6_Vuw_vlsr_VuwR(lo11, 16));
            high1 = Q6_Vw_vadd_VwVw(high1, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(lo10, low1), 1));
            high1 = Q6_Vw_vadd_VwVw(high1, Q6_Vw_vmpyie_VwVuh(p1v, vm2));
            const HVX_Vector unb1 = low1;
            low1 = Q6_Vw_vadd_VwVw(low1, bias);
            high1 = Q6_Vw_vadd_VwVw(high1, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(unb1, low1), 1));
            const HVX_Vector err1 = Q6_Vw_vadd_VwVw(abs_p1, margin);
            good1 = Q6_Q_and_QQ(good1, Q6_Q_vcmp_gt_VuwVuw(low1, err1));
            good1 = Q6_Q_and_QQ(good1, Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vsub_VwVw(zero, low1), err1));
            const HVX_Vector res1 = Q6_Vw_vmin_VwVw(max_code, Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(high1, off_o)));

            *(HVX_Vector *)(product + begin) = Q6_Vuh_vpack_VwVw_sat(res1, res0);

            HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_and_QQ(good0, good1)), -1);
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
            const int needs_fallback = Q6_R_vextract_VR(bad, 0) != 0;
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
            if (sampled) {
                const uint64_t now = fixed_prefill_swiglu_lut_now();
                math_ticks += now - stamp;
                stamp = now;
            }
#endif
            if (__builtin_expect(needs_fallback, 0)) {
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT
                if (vtcm_scratch) *(HVX_Vector *)silu_lanes = vl;
#endif
                int32_t flags[32] __attribute__((aligned(128)));
                *(HVX_Vector *)flags = Q6_V_vmux_QVV(good0, one, zero);
                swiglu_fallback_32(silu_lanes, up + begin, &silu, &up_encoding, &out, multiplier, flags, product + begin);
                *(HVX_Vector *)flags = Q6_V_vmux_QVV(good1, one, zero);
                swiglu_fallback_32(silu_lanes + 32, up + begin + 32, &silu, &up_encoding, &out, multiplier, flags, product + begin + 32);
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
                if (sampled) {
                    fallback_ticks += fixed_prefill_swiglu_lut_now() - stamp;
                    ++rejected_blocks;
                }
#endif
            }
        }
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
        fixed_prefill_swiglu_lut_record(lookup_ticks, math_ticks, fallback_ticks,
                                       samples, rejected_blocks);
#endif
#else
        int32_t lo_out[32] __attribute__((aligned(128)));
        int32_t hi_out[32] __attribute__((aligned(128)));
        for (; begin + 64 <= count; begin += 64) {
            const uint16_t *g = gate + begin;
            for (size_t lane = 0; lane < 64; ++lane) silu_lanes[lane] = table[g[lane]];
            rope_mul_hvx_32(silu_lanes, up + begin, 0, &silu, &up_encoding, &out, multiplier, lo_out);
            rope_mul_hvx_32(silu_lanes, up + begin, 1, &silu, &up_encoding, &out, multiplier, hi_out);
            *(HVX_Vector *)(product + begin) = Q6_Vuh_vpack_VwVw_sat(
                *(const HVX_Vector *)hi_out, *(const HVX_Vector *)lo_out);
        }
#endif
        for (; begin < count; ++begin)
            product[begin] = swiglu_code(table[gate[begin]], up[begin], silu, up_encoding, out, multiplier);
        return 0;
    }
#endif
#if !(defined(DECODER_BLOCK_FIXED_T512_SWIGLU_NATIVE_INT) && defined(DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT) && \
      defined(__HVX__) && !defined(FIXED_PREFILL_SWIGLU_STATS) && !defined(FIXED_PREFILL_ROPE_STATS) && \
      !defined(FIXED_PREFILL_MUTATION))
    for (size_t begin = 0; begin < count; begin += 64) {
        const size_t lanes = count - begin < 64 ? count - begin : 64;
        uint16_t gate_lanes[64] __attribute__((aligned(128)));
        uint16_t up_lanes[64] __attribute__((aligned(128)));
        uint16_t out_lanes[64] __attribute__((aligned(128)));
        if (lanes == 64) {
            *(HVX_Vector *)gate_lanes = *(const HVX_Vector *)(gate + begin);
            *(HVX_Vector *)up_lanes = *(const HVX_Vector *)(up + begin);
        } else {
            for (size_t lane = 0; lane < lanes; ++lane) {
                gate_lanes[lane] = gate[begin + lane];
                up_lanes[lane] = up[begin + lane];
            }
        }
        for (size_t lane = 0; lane < lanes; ++lane) {
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER
            out_lanes[lane] = swiglu_code(table[gate_lanes[lane]], up_lanes[lane],
                                          silu, up_encoding, out, multiplier);
#else
            const double silu_real = silu.scale * ((int64_t)table[gate_lanes[lane]] + silu.offset);
            const double up_real = up_encoding.scale * ((int64_t)up_lanes[lane] + up_encoding.offset);
            out_lanes[lane] = node_code(silu_real * up_real, out);
#endif
        }
        if (lanes == 64)
            *(HVX_Vector *)(product + begin) = *(const HVX_Vector *)out_lanes;
        else
            for (size_t lane = 0; lane < lanes; ++lane) product[begin + lane] = out_lanes[lane];
    }
    return 0;
#endif
#else
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_INTEGER
    for (size_t i = 0; i < count; ++i)
        product[i] = swiglu_code(table[gate[i]], up[i], silu, up_encoding, out, multiplier);
    return 0;
#else
    return fixed_prefill_swiglu_codes(gate, up, count, table, silu, up_encoding, out, product);
#endif
#endif
}

int fixed_prefill_swiglu_hvx(const uint16_t *gate, const uint16_t *up, size_t count,
                             const uint16_t *table, struct fixed_encoding silu,
                             struct fixed_encoding up_encoding, struct fixed_encoding out,
                             uint16_t *product) {
    return swiglu_hvx_impl(gate, up, count, table, silu, up_encoding, out, product, NULL);
}

#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL
int fixed_prefill_swiglu_part(const void *context, size_t first, size_t rows, size_t worker_idx) {
    const struct fixed_prefill_swiglu_work *work = context;
    if (!work || !work->gate || !work->up || !work->table || !work->product || !rows ||
        first >= DECODER_BLOCK_BATCH || rows > DECODER_BLOCK_BATCH - first) return -1;
    const size_t at = first * DECODER_BLOCK_FFN;
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT
    if (work->vtcm_scratch && worker_idx >= 4u) return -1;
    uint16_t *slot_scratch = work->vtcm_scratch ? (work->vtcm_scratch + worker_idx * 64u) : NULL;
    return swiglu_hvx_impl(work->gate + at, work->up + at, rows * DECODER_BLOCK_FFN,
                           work->table, work->silu, work->up_encoding, work->out,
                           work->product + at, slot_scratch);
#else
    (void)worker_idx;
    return swiglu_hvx_impl(work->gate + at, work->up + at, rows * DECODER_BLOCK_FFN,
                           work->table, work->silu, work->up_encoding, work->out,
                           work->product + at, NULL);
#endif
}
#endif
