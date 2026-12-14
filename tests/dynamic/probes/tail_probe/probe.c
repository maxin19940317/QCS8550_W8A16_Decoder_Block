// Tail probe: per-output-value cost of the current scalar tail against a vectorized tail that reads an
// INT32 sum plane. The vector mode uses qf32 multiplies, so it measures cost, not bit-identity.
// Usage: <report file> tail <tokens> <count>
#include "kernels.h"
#include <HAP_perf.h>
#include <HAP_power.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

enum { REPEATS = 8, WARMUP = 2 };
static FILE *report;
#define SAY(...) do { fprintf(report, __VA_ARGS__); fflush(report); } while (0)
static const double HZ = 19200000.0;

static int vote_turbo(void) {
    HAP_power_request_t request;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_apptype;
    request.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if (HAP_power_set((void *)&report, &request)) return -1;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_DCVS_v3;
    request.dcvs_v3.set_dcvs_enable = TRUE;
    request.dcvs_v3.dcvs_enable = FALSE;
    request.dcvs_v3.set_core_params = TRUE;
    request.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_TURBO;
    request.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_TURBO;
    request.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO;
    request.dcvs_v3.set_bus_params = TRUE;
    request.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_TURBO;
    request.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_TURBO;
    request.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO;
    return HAP_power_set((void *)&report, &request);
}

static uint64_t ticks(void) { return HAP_perf_get_qtimer_count(); }
static uint32_t state = 0x2545F491u;
static uint32_t next_random(void) { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; }

// The production tail of one part: scale, then a finiteness scan.
static int tail_scalar(const int64_t *sum, const float *d, const float *a_scales, float *y, int tokens, int count) {
    int bad = 0;
    for (int t = 0; t < tokens; ++t) {
        decoder_scale_output(sum + (size_t)t * count, d, a_scales[t], count, y + (size_t)t * count);
        for (int i = 0; i < count; ++i) bad |= !isfinite(y[(size_t)t * count + i]);
    }
    return bad;
}

// Same shape with an INT32 sum plane, so the conversion is INT32 -> FP32 instead of INT64 -> FP32.
static int tail_scalar_int32(const int32_t *sum32, const float *d, const float *a_scales, float *y, int tokens,
                             int count) {
    int bad = 0;
    for (int t = 0; t < tokens; ++t) {
        const int32_t *s = sum32 + (size_t)t * count;
        float *row = y + (size_t)t * count;
        const float a_scale = a_scales[t];
        for (int n = 0; n < count; ++n) {
            const float p1 = d[n] * a_scale;
            const float t1 = (float)s[n];
            row[n] = t1 * p1;
        }
        for (int i = 0; i < count; ++i) bad |= !isfinite(row[i]);
    }
    return bad;
}

// Vectorized tail over an INT32 sum plane: vconv_sf_w is RNE, the multiplies are qf32.
static int tail_vector(const int32_t *sum32, const float *d, const float *a_scales, float *y, int tokens,
                       int count) {
    const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1);
    const HVX_Vector expmask = Q6_V_vsplat_R(0xFF), shift23 = Q6_V_vsplat_R(23);
    HVX_Vector bad = zero;
    for (int t = 0; t < tokens; ++t) {
        const HVX_Vector va = Q6_V_vsplat_R(*(const int *)&a_scales[t]);
        const int32_t *s = sum32 + (size_t)t * count;
        float *row = y + (size_t)t * count;
        for (int n = 0; n < count; n += 32) {
            const HVX_Vector t1 = Q6_Vsf_equals_Vw(*(const HVX_Vector *)(s + n));
            const HVX_Vector dv = *(const HVX_Vector *)(d + n);
            const HVX_Vector p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(dv, va));
            const HVX_Vector yv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t1, p1));
            *(HVX_Vector *)(row + n) = yv;
            const HVX_Vector e = Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(yv, shift23), expmask);
            bad = Q6_V_vor_VV(bad, Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(e, expmask), one, zero));
        }
    }
    int32_t probe[32] __attribute__((aligned(128)));
    *(HVX_Vector *)probe = bad;
    int any = 0;
    for (int i = 0; i < 32; ++i) any |= probe[i];
    return any;
}

int main(int argc, char **argv) {
    if (argc != 5 || strcmp(argv[2], "tail") || !(report = fopen(argv[1], "w"))) return 4;
    const int tokens = atoi(argv[3]), count = atoi(argv[4]);
    if (tokens <= 0 || count <= 0 || count % 32) return 5;
    if (vote_turbo()) { SAY("RESULT vote=FAIL\n"); return 6; }

    const size_t total = (size_t)tokens * count;
    int64_t *sum = memalign(128, total * sizeof(int64_t));
    int32_t *sum32 = memalign(128, total * sizeof(int32_t));
    float *d = memalign(128, (size_t)count * sizeof(float));
    float *a_scales = memalign(128, (size_t)tokens * sizeof(float));
    float *y = memalign(128, total * sizeof(float));
    if (!sum || !sum32 || !d || !a_scales || !y) { SAY("RESULT alloc=FAIL\n"); return 7; }
    for (size_t i = 0; i < total; ++i) {
        const int32_t v = (int32_t)(next_random() & 0x3FFFFFFFu) - 0x1FFFFFFFu;
        sum32[i] = v;
        sum[i] = v;  // the INT64 plane carries the same value, so both modes see the same data
    }
    for (int n = 0; n < count; ++n) d[n] = (float)(int)(next_random() % 1000 - 500) * 1e-6f + 2e-5f;
    for (int t = 0; t < tokens; ++t) a_scales[t] = (float)(int)(next_random() % 1000 + 1) * 1e-6f;

    const double values = (double)total;
    SAY("RESULT tail tokens=%d count=%d values=%.0f\n", tokens, count, values);

    double best[3] = {1e30, 1e30, 1e30};
    int bad[3] = {0, 0, 0};
    for (int rep = 0; rep < WARMUP + REPEATS; ++rep) {
        uint64_t t0 = ticks();
        bad[0] |= tail_scalar(sum, d, a_scales, y, tokens, count);
        uint64_t t1 = ticks();
        bad[1] |= tail_scalar_int32(sum32, d, a_scales, y, tokens, count);
        uint64_t t2 = ticks();
        bad[2] |= tail_vector(sum32, d, a_scales, y, tokens, count);
        uint64_t t3 = ticks();
        if (rep < WARMUP) continue;
        const double a = (double)(t1 - t0) / HZ * 1e9 / values;
        const double b = (double)(t2 - t1) / HZ * 1e9 / values;
        const double c = (double)(t3 - t2) / HZ * 1e9 / values;
        if (a < best[0]) best[0] = a;
        if (b < best[1]) best[1] = b;
        if (c < best[2]) best[2] = c;
    }
    SAY("RESULT scalar_int64 ns_per_value=%.3f nonfinite=%d\n", best[0], bad[0]);
    SAY("RESULT scalar_int32 ns_per_value=%.3f nonfinite=%d\n", best[1], bad[1]);
    SAY("RESULT vector_int32 ns_per_value=%.3f nonfinite=%d\n", best[2], bad[2]);
    SAY("RESULT ratio scalar_int64/vector_int32=%.2f\n", best[0] / best[2]);
    fclose(report);
    return 0;
}
