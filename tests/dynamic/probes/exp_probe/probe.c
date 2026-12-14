// Feasibility probe for replacing the device libm expf with Qualcomm's HVX array exponential.
// It measures bit identity and throughput only; it is not a production kernel.
#include <HAP_perf.h>
#include <HAP_power.h>
#include <inttypes.h>
#include <math.h>
#include <qhmath_hvx/qhmath_hvx.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef EXP_PROBE_SIM
enum { ACCURACY_VALUES = 8192, PAD_VALUES = 32, WARMUP = 0, REPEATS = 1, BENCH_VALUES = 4864 };
#else
enum { ACCURACY_VALUES = 65536, PAD_VALUES = 32, WARMUP = 2, REPEATS = 8, BENCH_VALUES = 1048576 };
#endif
static const double QTIMER_HZ = 19200000.0;
static FILE *report;
static volatile uint32_t sink;

#define SAY(...) do { fprintf(report, __VA_ARGS__); fflush(report); } while (0)

static uint32_t float_bits(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}

static float bits_float(uint32_t bits) {
    float x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

static uint32_t random_state = 0x2545F491u;
static uint32_t next_random(void) {
    random_state ^= random_state << 13;
    random_state ^= random_state >> 17;
    random_state ^= random_state << 5;
    return random_state;
}

static int vote_turbo(void) {
#ifdef EXP_PROBE_SIM
    return 0;
#else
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
#endif
}

static void fill_range(float *input, int count, float low, float high) {
    for (int i = 0; i < count; ++i) {
        const float unit = (float)(next_random() & 0x00FFFFFFu) * (1.0f / 16777216.0f);
        input[i] = low + unit * (high - low);
    }
}

static void fill_boundaries(float *input, int count) {
    static const uint32_t special[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
        0x3f800000u, 0xbf800000u, 0x3f317218u, 0xbf317218u,
        0x42b00000u, 0xc2b00000u, 0x42b17218u, 0xc2b17218u,
        0x42b20000u, 0xc2b20000u, 0x42cff1b5u, 0xc2cff1b5u,
    };
    const int n_special = (int)(sizeof(special) / sizeof(special[0]));
    for (int i = 0; i < count; ++i) {
        if (i < n_special) {
            input[i] = bits_float(special[i]);
        } else {
            const int32_t step = (int32_t)(i - n_special) - (count - n_special) / 2;
            input[i] = (float)step * (190.0f / (float)(count - n_special));
        }
    }
}

static int compare_case(const char *name, float *input, float *reference, float *candidate, int count) {
    for (int i = 0; i < count; ++i) reference[i] = expf(input[i]);
    const int status = qhmath_hvx_exp_af(input, candidate, (uint32_t)count);
    uint64_t mismatches = 0, nonfinite = 0;
    uint32_t max_ulp = 0, first_in = 0, first_ref = 0, first_got = 0;
    for (int i = 0; i < count; ++i) {
        const uint32_t want = float_bits(reference[i]), got = float_bits(candidate[i]);
        if (want == got) continue;
        if (!mismatches) {
            first_in = float_bits(input[i]);
            first_ref = want;
            first_got = got;
        }
        ++mismatches;
        if (!isfinite(reference[i]) || !isfinite(candidate[i])) {
            ++nonfinite;
        } else {
            const uint32_t ulp = want > got ? want - got : got - want;
            if (ulp > max_ulp) max_ulp = ulp;
        }
    }
    SAY("ACCURACY case=%s count=%d status=%d mismatches=%llu nonfinite=%llu max_ulp=%" PRIu32 " "
        "first_in=%08" PRIx32 " first_ref=%08" PRIx32 " first_got=%08" PRIx32 "\n",
        name, count, status, (unsigned long long)mismatches, (unsigned long long)nonfinite,
        max_ulp, first_in, first_ref, first_got);
    return status || mismatches;
}

static uint64_t ticks(void) { return HAP_perf_get_qtimer_count(); }

static uint32_t consume(const float *output, int count) {
    uint32_t value = 0;
    for (int i = 0; i < count; i += 31) value ^= float_bits(output[i]);
    return value;
}

static double time_scalar(const float *input, float *output, int count, int loops) {
    const uint64_t start = ticks();
    for (int loop = 0; loop < loops; ++loop) {
        for (int i = 0; i < count; ++i) output[i] = expf(input[i]);
        sink ^= consume(output, count);
    }
    return (double)(ticks() - start) / QTIMER_HZ * 1e9 / ((double)count * loops);
}

static double time_hvx(float *input, float *output, int count, int loops) {
    const uint64_t start = ticks();
    for (int loop = 0; loop < loops; ++loop) {
        if (qhmath_hvx_exp_af(input, output, (uint32_t)count)) return -1.0;
        sink ^= consume(output, count);
    }
    return (double)(ticks() - start) / QTIMER_HZ * 1e9 / ((double)count * loops);
}

static void benchmark(float *input, float *output, int count) {
    const int loops = BENCH_VALUES / count > 1 ? BENCH_VALUES / count : 1;
    double scalar_best = 1e30, hvx_best = 1e30;
    fill_range(input, count + PAD_VALUES, -10.0f, 10.0f);
    for (int rep = 0; rep < WARMUP + REPEATS; ++rep) {
        const double scalar = time_scalar(input, output, count, loops);
        const double hvx = time_hvx(input, output, count, loops);
        if (rep >= WARMUP && scalar < scalar_best) scalar_best = scalar;
        if (rep >= WARMUP && hvx >= 0.0 && hvx < hvx_best) hvx_best = hvx;
    }
    SAY("PERF count=%d loops=%d scalar_ns=%.3f hvx_ns=%.3f speedup=%.3f\n",
        count, loops, scalar_best, hvx_best, scalar_best / hvx_best);
}

int main(int argc, char **argv) {
    report = argc == 2 ? fopen(argv[1], "w") : stdout;
    if (!report) return 4;
    if (vote_turbo()) {
        SAY("EXP_PROBE vote=FAIL\n");
        return 5;
    }
    float *input = memalign(128, (ACCURACY_VALUES + PAD_VALUES) * sizeof(float));
    float *reference = memalign(128, (ACCURACY_VALUES + PAD_VALUES) * sizeof(float));
    float *candidate = memalign(128, (ACCURACY_VALUES + PAD_VALUES) * sizeof(float));
    if (!input || !reference || !candidate) {
        SAY("EXP_PROBE alloc=FAIL\n");
        return 6;
    }

    int failed = 0;
    fill_range(input, ACCURACY_VALUES, -100.0f, 0.0f);
    failed |= compare_case("softmax", input, reference, candidate, ACCURACY_VALUES);
    fill_range(input, ACCURACY_VALUES, -20.0f, 20.0f);
    failed |= compare_case("swiglu", input, reference, candidate, ACCURACY_VALUES);
    fill_boundaries(input, ACCURACY_VALUES);
    failed |= compare_case("boundaries", input, reference, candidate, ACCURACY_VALUES);

    static const int sizes[] = {32, 64, 128, 256, 512, 4864};
    for (unsigned i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i)
        benchmark(input, candidate, sizes[i]);

    SAY("EXP_PROBE completed=1 exact=%d sink=%08" PRIx32 "\n", !failed, sink);
    free(candidate);
    free(reference);
    free(input);
    if (report != stdout) fclose(report);
    return 0;
}
