#include <HAP_perf.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels.h"
#include "swiglu_hvx.h"

enum {
    ROWS = 64,
    WIDTH = 4864,
    TILE = 32,
    ELEMENTS = ROWS * WIDTH,
    REPS = 3
};

static int64_t gate_sum[ELEMENTS] __attribute__((aligned(128)));
static int64_t up_sum[ELEMENTS] __attribute__((aligned(128)));
static int32_t gate_sum32[ELEMENTS] __attribute__((aligned(128)));
static int32_t up_sum32[ELEMENTS] __attribute__((aligned(128)));
static float gate_scale[WIDTH] __attribute__((aligned(128)));
static float up_scale[WIDTH] __attribute__((aligned(128)));
static float staged_gate[ELEMENTS] __attribute__((aligned(128)));
static float staged_up[ELEMENTS] __attribute__((aligned(128)));
static float fused_exact[ELEMENTS] __attribute__((aligned(128)));
static float fused_approx[ELEMENTS] __attribute__((aligned(128)));
static float tile_gate[TILE] __attribute__((aligned(128)));
static float tile_up[TILE] __attribute__((aligned(128)));
static float swiglu_scratch[TILE] __attribute__((aligned(128)));
static int16_t staged_aq[ELEMENTS] __attribute__((aligned(128)));
static int16_t exact_aq[ELEMENTS] __attribute__((aligned(128)));
static int16_t approx_aq[ELEMENTS] __attribute__((aligned(128)));
static uint32_t staged_amax[ROWS];
static uint32_t exact_amax[ROWS];
static uint32_t approx_amax[ROWS];
static float staged_a_scale[ROWS];
static float exact_a_scale[ROWS];
static float approx_a_scale[ROWS];
static int16_t zero_aq[WIDTH] __attribute__((aligned(128)));
static float zero_values[WIDTH] __attribute__((aligned(128)));

static int init_inputs(void) {
    for (int i = 0; i < WIDTH; ++i) {
        gate_scale[i] = 0.0035f + (float)(i % 23) * 0.0001f;
        up_scale[i] = 0.0028f + (float)(i % 19) * 0.00013f;
    }
    for (int row = 0; row < ROWS; ++row) {
        for (int i = 0; i < WIDTH; ++i) {
            const size_t at = (size_t)row * WIDTH + i;
            const int32_t g = (int32_t)((row * 7919u + (unsigned)i * 104729u) % 1000001u) - 500000;
            const int32_t u = (int32_t)((row * 1543u + (unsigned)i * 13007u + 271u) % 1000001u) - 500000;
            gate_sum[at] = g;
            up_sum[at] = u;
            gate_sum32[at] = g;
            up_sum32[at] = u;
        }
    }
    return 0;
}

static uint32_t float_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static int accumulate_amax(const float *tile, int count, uint32_t *amax_bits) {
    for (int i = 0; i < count; ++i) {
        const uint32_t bits = float_bits(tile[i]) & 0x7fffffffu;
        if (bits >= 0x7f800000u) {
            *amax_bits = UINT32_MAX;
            return -1;
        }
        if (bits > *amax_bits) *amax_bits = bits;
    }
    return 0;
}

static int quantize_row_with_amax(const float *z, uint32_t amax, int16_t *aq, float *scale_out) {
    if (amax == UINT32_MAX) return -1;
    decoder_quantize_values_exact_hvx(z, amax, WIDTH, aq, scale_out);
    return 0;
}

static int run_staged(void) {
    const float input_scale = 0.0025f;
    for (int row = 0; row < ROWS; ++row) {
        const size_t at = (size_t)row * WIDTH;
        decoder_scale_output(gate_sum + at, gate_scale, input_scale, WIDTH, staged_gate + at);
        decoder_scale_output(up_sum + at, up_scale, input_scale, WIDTH, staged_up + at);
        for (int i = 0; i < WIDTH; ++i)
            staged_gate[at + i] = staged_gate[at + i] /
                (1.0f + expf(-staged_gate[at + i])) * staged_up[at + i];
        staged_amax[row] = decoder_quant_amax(staged_gate + at, WIDTH);
        if (quantize_row_with_amax(staged_gate + at, staged_amax[row],
                                   staged_aq + at, staged_a_scale + row))
            return -1;
    }
    return 0;
}

static int run_fused_exact(void) {
    const float input_scale = 0.0025f;
    for (int row = 0; row < ROWS; ++row) {
        const size_t row_at = (size_t)row * WIDTH;
        uint32_t row_amax = 0;
        for (int begin = 0; begin < WIDTH; begin += TILE) {
            if (decoder_scale_output_hvx(gate_sum32 + row_at + begin, gate_scale + begin,
                                         input_scale, TILE, tile_gate) ||
                decoder_scale_output_hvx(up_sum32 + row_at + begin, up_scale + begin,
                                         input_scale, TILE, tile_up))
                return -1;
            for (int i = 0; i < TILE; ++i)
                fused_exact[row_at + begin + i] =
                    tile_gate[i] / (1.0f + expf(-tile_gate[i])) * tile_up[i];
            if (accumulate_amax(fused_exact + row_at + begin, TILE, &row_amax))
                return -1;
        }
        exact_amax[row] = row_amax;
        if (quantize_row_with_amax(fused_exact + row_at, row_amax,
                                   exact_aq + row_at, exact_a_scale + row))
            return -1;
    }
    return 0;
}

static int run_fused_approx(void) {
    const float input_scale = 0.0025f;
    for (int row = 0; row < ROWS; ++row) {
        const size_t row_at = (size_t)row * WIDTH;
        uint32_t row_amax = 0;
        for (int begin = 0; begin < WIDTH; begin += TILE) {
            if (decoder_scale_output_hvx(gate_sum32 + row_at + begin, gate_scale + begin,
                                         input_scale, TILE, tile_gate) ||
                decoder_scale_output_hvx(up_sum32 + row_at + begin, up_scale + begin,
                                         input_scale, TILE, tile_up))
                return -1;
            if (decoder_block_swiglu_hvx(tile_gate, tile_up, TILE, swiglu_scratch,
                                         TILE, 0, NULL))
                return -1;
            for (int i = 0; i < TILE; ++i)
                if (!isfinite(tile_gate[i])) return -1;
            if (accumulate_amax(tile_gate, TILE, &row_amax)) return -1;
            memcpy(fused_approx + row_at + begin, tile_gate, TILE * sizeof(float));
        }
        approx_amax[row] = row_amax;
        if (quantize_row_with_amax(fused_approx + row_at, row_amax,
                                   approx_aq + row_at, approx_a_scale + row))
            return -1;
    }
    return 0;
}

typedef int (*runner)(void);

static uint64_t median3(uint64_t a[REPS]) {
    for (int i = 1; i < REPS; ++i)
        for (int j = i; j > 0 && a[j] < a[j - 1]; --j) {
            const uint64_t t = a[j];
            a[j] = a[j - 1];
            a[j - 1] = t;
        }
    return a[REPS / 2];
}

static int time_runner(const char *name, runner run) {
    uint64_t elapsed[REPS];
    if (run()) return -1;
    for (int i = 0; i < REPS; ++i) {
        const uint64_t start = HAP_perf_get_qtimer_count();
        if (run()) return -1;
        elapsed[i] = HAP_perf_get_qtimer_count() - start;
    }
    printf("TIME arm=%s rows=%d width=%d reps=%d median_ticks=%llu median_ms=%.3f\n",
           name, ROWS, WIDTH, REPS, (unsigned long long)median3(elapsed),
           (double)median3(elapsed) / 19200.0);
    return 0;
}

static int verify_exact(void) {
    int rows_with_scale_mismatch = 0;
    for (int row = 0; row < ROWS; ++row) {
        if (staged_amax[row] != exact_amax[row] ||
            memcmp(staged_a_scale + row, exact_a_scale + row, sizeof(float)))
            ++rows_with_scale_mismatch;
    }
    const int output_equal = memcmp(staged_gate, fused_exact, sizeof(staged_gate)) == 0;
    const int quant_equal = memcmp(staged_aq, exact_aq, sizeof(staged_aq)) == 0;
    printf("EXACT output_bitwise=%d a16_bitwise=%d row_scale_or_amax_mismatches=%d\n",
           output_equal, quant_equal, rows_with_scale_mismatch);
    return output_equal && quant_equal && rows_with_scale_mismatch == 0 ? 0 : -1;
}

static int verify_approx(void) {
    double error2 = 0.0, reference2 = 0.0;
    float max_abs = 0.0f;
    uint64_t quant_mismatches = 0;
    int amax_mismatches = 0;
    int nonfinite = 0;
    for (size_t i = 0; i < ELEMENTS; ++i) {
        if (!isfinite(fused_approx[i]) || !isfinite(staged_gate[i])) {
            ++nonfinite;
            continue;
        }
        const float delta = fused_approx[i] - staged_gate[i];
        const float error = fabsf(delta);
        if (!isfinite(delta) || !isfinite(error)) {
            ++nonfinite;
            continue;
        }
        if (error > max_abs) max_abs = error;
        error2 += (double)delta * delta;
        reference2 += (double)staged_gate[i] * staged_gate[i];
        quant_mismatches += approx_aq[i] != staged_aq[i];
    }
    if (!isfinite(error2) || !isfinite(reference2) || reference2 == 0.0) ++nonfinite;
    for (int row = 0; row < ROWS; ++row)
        amax_mismatches += approx_amax[row] != staged_amax[row];
    const double relative = sqrt(error2 / reference2);
    printf("APPROX relative_l2=%.9g max_abs=%.9g quant_mismatches=%llu/%d "
           "amax_row_mismatches=%d nonfinite=%d\n",
           relative, max_abs, (unsigned long long)quant_mismatches, ELEMENTS,
           amax_mismatches, nonfinite);
    return nonfinite == 0 && isfinite(relative) &&
        relative <= 2e-6 && max_abs <= 2e-5f ? 0 : -1;
}

static int verify_amax_boundaries(void) {
    float values[2 * TILE] __attribute__((aligned(128)));
    uint32_t max_bits = 0;
    memset(values, 0, sizeof(values));
    if (accumulate_amax(values, TILE, &max_bits) || max_bits != 0) return -1;
    values[TILE + 3] = -3.5f;
    if (accumulate_amax(values + TILE, TILE, &max_bits) ||
        max_bits != float_bits(3.5f))
        return -1;

    max_bits = 0;
    if (accumulate_amax(values, 2 * TILE, &max_bits) ||
        max_bits != float_bits(3.5f))
        return -1;

    static const float nonfinite[] = {INFINITY, -INFINITY, NAN};
    for (size_t i = 0; i < sizeof(nonfinite) / sizeof(nonfinite[0]); ++i) {
        max_bits = 0;
        values[0] = 1.0f;
        values[1] = nonfinite[i];
        if (accumulate_amax(values, 2, &max_bits) == 0 || max_bits != UINT32_MAX)
            return -1;
    }

    float zero_scale = -1.0f;
    memset(zero_values, 0, sizeof(zero_values));
    if (quantize_row_with_amax(zero_values, 0, zero_aq, &zero_scale) ||
        zero_scale != 0.0f)
        return -1;
    for (int i = 0; i < WIDTH; ++i)
        if (zero_aq[i] != 0) return -1;

    printf("BOUNDARY zero_amax=0 zero_scale=0 nonfinite_rejected=3 cross_tile_max=3.5 PASS\n");
    return 0;
}

static int verify_zero_row(void) {
    const size_t bytes = (size_t)WIDTH * sizeof(int64_t);
    const size_t bytes32 = (size_t)WIDTH * sizeof(int32_t);
    memset(gate_sum, 0, bytes);
    memset(up_sum, 0, bytes);
    memset(gate_sum32, 0, bytes32);
    memset(up_sum32, 0, bytes32);
    const int status = run_staged() || run_fused_exact() || run_fused_approx();
    int failed = status != 0 || staged_amax[0] != 0 ||
        exact_amax[0] != 0 || approx_amax[0] != 0 ||
        staged_a_scale[0] != 0.0f || exact_a_scale[0] != 0.0f ||
        approx_a_scale[0] != 0.0f;
    for (int i = 0; i < WIDTH && !failed; ++i)
        failed = staged_gate[i] != 0.0f || fused_exact[i] != 0.0f ||
            fused_approx[i] != 0.0f || staged_aq[i] != 0 ||
            exact_aq[i] != 0 || approx_aq[i] != 0;
    printf("BOUNDARY full_zero_row=%s\n", failed ? "FAIL" : "PASS");
    return failed ? -1 : 0;
}

int main(void) {
    if (init_inputs() || run_staged() || run_fused_exact() || run_fused_approx())
        return 2;
    if (verify_amax_boundaries() || verify_exact() || verify_approx() ||
        verify_zero_row())
        return 1;
    if (init_inputs() || run_staged() || run_fused_exact() || run_fused_approx())
        return 2;
    if (time_runner("staged_scalar", run_staged) ||
        time_runner("fused_tile_exact", run_fused_exact) ||
        time_runner("fused_tile_qhmath", run_fused_approx))
        return 2;
    puts("FFN_FUSION_PROBE PASS synthetic_hmx_sums=1 generated_amax=1 hmx_executed=0 device=0");
    return 0;
}
