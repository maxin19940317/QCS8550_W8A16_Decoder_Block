#include "decoder_block.h"
#include "ffn_parallel.h"
#include "kernels.h"
#include "linear_hmx.h"
#include "worker_pool.h"

#include <HAP_compute_res.h>
#include <HAP_power.h>
#include <hexkl_micro.h>
#include <math.h>
#include <qurt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ROWS = DECODER_HMX_ROWS, WIDTH = DECODER_BLOCK_FFN, K = DECODER_BLOCK_HIDDEN,
       TILE = 32, PARTS = 4, WEIGHT_OPS = 2 };

static int8_t *weights[WEIGHT_OPS];
static int16_t *activation;
static int64_t *gate_sums, *up_sums;
static float *gate_scale, *up_scale, *a_scales;
static float *baseline_gate, *baseline_up, *baseline_z, *candidate_z;
static int16_t *baseline_aq, *candidate_aq;
static float baseline_scale[ROWS], candidate_scale[ROWS];
static uint32_t baseline_amax[ROWS], candidate_amax[ROWS];
static float *tile_gate, *tile_up, *worker_scratch;
static uint8_t low[WIDTH] __attribute__((aligned(128)));
static int8_t high[WIDTH] __attribute__((aligned(128)));
static int64_t nonfinite_sums[ROWS * TILE] __attribute__((aligned(128)));
static int32_t nonfinite_sums32[ROWS * TILE] __attribute__((aligned(128)));
static uint8_t nonfinite_safe[TILE];
static float nonfinite_scales[ROWS] __attribute__((aligned(128)));
static float nonfinite_gate_d[TILE] __attribute__((aligned(128)));
static float nonfinite_up_d[TILE] __attribute__((aligned(128)));
static float nonfinite_gate[ROWS * TILE] __attribute__((aligned(128)));
static float nonfinite_up[ROWS * TILE] __attribute__((aligned(128)));

static void *aligned_zero(size_t bytes) {
    void *p = memalign(2048, bytes);
    if (p) memset(p, 0, bytes);
    return p;
}

static int allocate_data(void) {
    const size_t matrix = (size_t)WIDTH * K;
    const size_t values = (size_t)ROWS * WIDTH;
    for (int op = 0; op < WEIGHT_OPS; ++op) weights[op] = aligned_zero(matrix);
    activation = aligned_zero(values * sizeof(*activation));
    gate_sums = aligned_zero(values * sizeof(*gate_sums));
    up_sums = aligned_zero(values * sizeof(*up_sums));
    gate_scale = aligned_zero(WIDTH * sizeof(*gate_scale));
    up_scale = aligned_zero(WIDTH * sizeof(*up_scale));
    a_scales = aligned_zero(ROWS * sizeof(*a_scales));
    baseline_gate = aligned_zero(values * sizeof(*baseline_gate));
    baseline_up = aligned_zero(values * sizeof(*baseline_up));
    baseline_z = aligned_zero(values * sizeof(*baseline_z));
    candidate_z = aligned_zero(values * sizeof(*candidate_z));
    baseline_aq = aligned_zero(values * sizeof(*baseline_aq));
    candidate_aq = aligned_zero(values * sizeof(*candidate_aq));
    tile_gate = aligned_zero((size_t)ROWS * TILE * sizeof(*tile_gate));
    tile_up = aligned_zero((size_t)ROWS * TILE * sizeof(*tile_up));
    worker_scratch = aligned_zero((size_t)PARTS * (WIDTH / 2) * sizeof(*worker_scratch));
    if (!weights[0] || !weights[1] || !activation || !gate_sums || !up_sums || !gate_scale ||
        !up_scale || !a_scales || !baseline_gate || !baseline_up || !baseline_z || !candidate_z ||
        !baseline_aq || !candidate_aq || !tile_gate || !tile_up || !worker_scratch)
        return -1;

    for (int op = 0; op < WEIGHT_OPS; ++op)
        for (int n = 0; n < WIDTH; ++n)
            for (int k = 0; k < K; ++k) {
                const unsigned seed = op ? 173u : 71u;
                weights[op][(size_t)n * K + k] =
                    (int8_t)((int)(((unsigned)n * 17u + (unsigned)k * 13u + seed) % 15u) - 7);
            }
    for (int op = 0; op < WEIGHT_OPS; ++op)
        memset(weights[op] + (size_t)3 * K, 127, K);
    for (int row = 0; row < ROWS; ++row) {
        a_scales[row] = 0.001f + (float)(row % 13) * 0.00001f;
        for (int k = 0; k < K; ++k) {
            const unsigned v = (unsigned)row * 7919u + (unsigned)k * 104729u + 1237u;
            activation[(size_t)row * K + k] = (int16_t)((int)(v % 65535u) - 32767);
        }
    }
    for (int n = 0; n < WIDTH; ++n) {
        gate_scale[n] = 0.000025f + (float)(n % 17) * 0.0000007f;
        up_scale[n] = 0.000021f + (float)(n % 13) * 0.0000009f;
    }
    return 0;
}

static int run_baseline(struct decoder_hmx *hmx, struct decoder_block_pool *pool, int swiglu_mode) {
    const int64_t *sum;
    if (decoder_hmx_dot(hmx, 0, activation, ROWS, 0, &sum)) return -1;
    memcpy(gate_sums, sum, (size_t)ROWS * WIDTH * sizeof(*sum));
    if (decoder_hmx_dot(hmx, 1, activation, ROWS, 0, &sum)) return -1;
    memcpy(up_sums, sum, (size_t)ROWS * WIDTH * sizeof(*sum));

    for (int row = 0; row < ROWS; ++row) {
        decoder_scale_output(gate_sums + (size_t)row * WIDTH, gate_scale, a_scales[row],
                             WIDTH, baseline_gate + (size_t)row * WIDTH);
        decoder_scale_output(up_sums + (size_t)row * WIDTH, up_scale, a_scales[row],
                             WIDTH, baseline_up + (size_t)row * WIDTH);
    }
    const struct decoder_block_ff ff = {
        .phase = DECODER_BLOCK_FF_TOKENS,
        .tokens = ROWS,
        .z = baseline_gate,
        .u = baseline_up,
        .aq = baseline_aq,
        .scale = baseline_scale,
        .bits = baseline_amax,
        .swiglu_mode = swiglu_mode,
        .swiglu_scratch = worker_scratch,
    };
    const struct decoder_block_job job = {.parts = PARTS, .ff = &ff};
    decoder_block_pool_run(pool, &job, low, high);
    for (int row = 0; row < ROWS; ++row)
        if (baseline_amax[row] == UINT32_MAX) return -1;
    memcpy(baseline_z, baseline_gate, (size_t)ROWS * WIDTH * sizeof(*baseline_z));
    return 0;
}

static int run_candidate(struct decoder_hmx *hmx, struct decoder_block_pool *pool, int swiglu_mode,
                         int *saw_safe_tile, int *saw_fallback_tile) {
    if (decoder_hmx_gate_up_begin(hmx, 0, 1, activation, ROWS)) return -1;
    memset(candidate_amax, 0, sizeof(candidate_amax));
    *saw_safe_tile = 0;
    *saw_fallback_tile = 0;
    for (;;) {
        int offset;
        const int64_t *g, *u;
        const int32_t *g32, *u32;
        const uint8_t *g_safe, *u_safe;
        const int next = decoder_hmx_gate_up_next(hmx, &offset, &g, &u, &g32, &u32, &g_safe, &u_safe);
        if (next == 1) break;
        if (next != 0) {
            decoder_hmx_gate_up_end(hmx);
            return -1;
        }
        int tile_safe = 1;
        for (int i = 0; i < TILE; ++i) tile_safe &= g_safe[i] && u_safe[i];
        *saw_safe_tile |= tile_safe;
        *saw_fallback_tile |= !tile_safe;
        if (decoder_block_scale_ffn_tile(g, u, g32, u32, g_safe, u_safe, 1, ROWS, offset,
                                         gate_scale, up_scale, a_scales, tile_gate, tile_up)) {
            decoder_hmx_gate_up_end(hmx);
            return -2;
        }
        int status[PARTS] = {0};
        const struct decoder_block_ffn_tile tile = {
            .tokens = ROWS,
            .output_offset = offset,
            .swiglu_mode = swiglu_mode,
            .gate_tile = tile_gate,
            .up_tile = tile_up,
            .z = candidate_z,
            .amax_bits = candidate_amax,
            .status = status,
            .scratch = worker_scratch,
            .scratch_stride = WIDTH / 2,
        };
        const struct decoder_block_job job = {.parts = PARTS, .ffn_tile = &tile};
        decoder_block_pool_run(pool, &job, low, high);
        for (int part = 0; part < PARTS; ++part)
            if (status[part]) {
                decoder_hmx_gate_up_end(hmx);
                return -2;
            }
    }
    decoder_hmx_gate_up_end(hmx);
    for (int row = 0; row < ROWS; ++row) {
        if (candidate_amax[row] == UINT32_MAX) return -2;
    }
    const struct decoder_block_ff quant = {
        .phase = DECODER_BLOCK_FF_QUANTIZE_TOKENS,
        .tokens = ROWS,
        .z = candidate_z,
        .aq = candidate_aq,
        .scale = candidate_scale,
        .bits = candidate_amax,
        .swiglu_mode = swiglu_mode,
        .swiglu_scratch = worker_scratch,
    };
    const struct decoder_block_job quant_job = {.parts = PARTS, .ff = &quant};
    decoder_block_pool_run(pool, &quant_job, low, high);
    return 0;
}

static int test_nonfinite_rejection(void) {
    memset(nonfinite_sums, 0, sizeof(nonfinite_sums));
    memset(nonfinite_scales, 0, sizeof(nonfinite_scales));
    nonfinite_gate_d[0] = 3.402823466e+38f;
    for (int i = 1; i < TILE; ++i) nonfinite_gate_d[i] = 1.0f;
    for (int i = 0; i < TILE; ++i) nonfinite_up_d[i] = 1.0f;
    nonfinite_scales[0] = 2.0f;
    nonfinite_sums[0] = INT64_MAX;
    return decoder_block_scale_ffn_tile(nonfinite_sums, nonfinite_sums, nonfinite_sums32,
                                        nonfinite_sums32, nonfinite_safe, nonfinite_safe, 0, ROWS, 0,
                                        nonfinite_gate_d, nonfinite_up_d, nonfinite_scales,
                                        nonfinite_gate, nonfinite_up) == 1 ? 0 : -1;
}

static int test_tile_abort_reset(struct decoder_hmx *hmx) {
    if (decoder_hmx_gate_up_begin(hmx, 0, 1, activation, ROWS)) return -1;
    const int64_t *gate_sums, *up_sums;
    const int32_t *gate_sums32, *up_sums32;
    const uint8_t *gate_safe, *up_safe;
    const int next = decoder_hmx_gate_up_next(hmx, NULL, &gate_sums, &up_sums, &gate_sums32, &up_sums32,
                                              &gate_safe, &up_safe);
    decoder_hmx_gate_up_end(hmx);
    if (next != -1) return -1;
    if (decoder_hmx_gate_up_begin(hmx, 0, 1, activation, ROWS)) return -1;
    decoder_hmx_gate_up_end(hmx);
    return 0;
}

int main(int argc, char **argv) {
    (void)argc;
    (void)argv;
    int rc = -1;
    struct decoder_hmx *hmx = NULL;
    struct decoder_block_pool pool = {0};
    int saw_safe_tile = 0, saw_fallback_tile = 0;
    if (allocate_data()) goto done;
    const int widths[WEIGHT_OPS] = {K, K};
    const int counts[WEIGHT_OPS] = {WIDTH, WIDTH};
    if (decoder_hmx_create((const int8_t *const *)weights, widths, counts, WEIGHT_OPS, &hmx)) goto done;
    if (decoder_hmx_lock(hmx)) goto done;
    if (test_tile_abort_reset(hmx)) goto unlock;
    if (decoder_block_pool_start(&pool, PARTS)) goto unlock;
    for (int mode = DECODER_BLOCK_SWIGLU_EXP; mode <= DECODER_BLOCK_SWIGLU_RECIP; ++mode) {
        if (run_baseline(hmx, &pool, mode) ||
            run_candidate(hmx, &pool, mode, &saw_safe_tile, &saw_fallback_tile))
            goto stop_pool;
        if (memcmp(baseline_z, candidate_z, (size_t)ROWS * WIDTH * sizeof(*baseline_z)) ||
            memcmp(baseline_aq, candidate_aq, (size_t)ROWS * WIDTH * sizeof(*baseline_aq)) ||
            memcmp(baseline_scale, candidate_scale, sizeof(baseline_scale)) ||
            memcmp(baseline_amax, candidate_amax, sizeof(baseline_amax)))
            goto stop_pool;
    }
    if (!saw_safe_tile || !saw_fallback_tile) goto stop_pool;
    if (test_nonfinite_rejection()) goto stop_pool;
    rc = 0;

stop_pool:
    decoder_block_pool_stop(&pool);
unlock:
    decoder_hmx_unlock(hmx);
done:
    if (hmx) decoder_hmx_destroy(hmx);
    printf("FFN_TILE_FUSION_SIM status=%s modes=exp,recip precision=bitwise amax=bitwise "
           "a16=bitwise narrow=safe-tile+int64-fallback nonfinite=checked abort-reset=checked workers=4\n",
           rc ? "FAIL" : "PASS");
    return rc;
}
