#define RMS_HVX_PROBE
#define RMS_HVX_AUDIT
#define main rms_probe_main
#include "probe.c"
#undef main

static void audit_conversion(FILE *report) {
    static const float fractions[] = {0.0f, 0.124f, 0.125f, 0.126f, 0.49f, 0.5f,
                                      0.51f, 0.874f, 0.875f, 0.876f, 0.999f};
    float values[32] __attribute__((aligned(128)));
    int32_t converted[32] __attribute__((aligned(128)));
    size_t count = 0, trunc_bad = 0, first = (size_t)-1;
    float first_value = 0;
    int32_t first_actual = 0, first_trunc = 0;
    for (size_t f = 0; f < sizeof fractions / sizeof fractions[0]; ++f) {
        for (int base = 0; base < 65536; base += 32) {
            for (int lane = 0; lane < 32; ++lane)
                values[lane] = (float)(base + lane) + fractions[f];
            *(HVX_Vector *)converted = Q6_Vw_equals_Vsf(*(HVX_Vector *)values);
            for (int lane = 0; lane < 32; ++lane) {
                const int32_t truncated = (int32_t)values[lane];
                if (converted[lane] != truncated) {
                    if (!trunc_bad) {
                        first = count;
                        first_value = values[lane];
                        first_actual = converted[lane];
                        first_trunc = truncated;
                    }
                    ++trunc_bad;
                }
                ++count;
            }
        }
    }
    CHECK(fprintf(report, "conversion count=%zu trunc_mismatch=%zu first=%zu value=%.9g actual=%d trunc=%d\n",
                  count, trunc_bad, first, (double)first_value, (int)first_actual, (int)first_trunc) > 0);
}

int main(int argc, char **argv) {
    CHECK(argc == 3);
    FILE *report = fopen(argv[1], "w");
    CHECK(report);
    char path[1024];
    size_t bytes;
    path_join(path, sizeof path, argv[2], "fixed_t512.bin");
    const uint8_t *profile = read_file(path, 0, &bytes);
    path_join(path, sizeof path, argv[2], "hidden_short.f32");
    const float *hidden = read_file(path, COUNT * sizeof(float), NULL);
    struct fixture *f = calloc(2, sizeof *f);
    CHECK(f);
    prepare(&f[0], profile, bytes, "hidden_in", "rms1", "rms1_gamma", "rms1_bias_reshape");
    prepare(&f[1], profile, bytes, "residual1", "rms2", "rms2_gamma", "rms2_bias_reshape");
    audit_conversion(report);
    for (size_t op = 0; op < 2; ++op) {
        f[op].control = malloc(COUNT * sizeof(uint16_t));
        f[op].hvx = malloc(COUNT * sizeof(uint16_t));
        path_join(path, sizeof path, argv[2], op ? "prefill.rms2.u16" : "prefill.rms1.u16");
        f[op].expected = read_file(path, COUNT * sizeof(uint16_t), NULL);
        if (op) {
            path_join(path, sizeof path, argv[2], "prefill.residual1.u16");
            f[op].input = read_file(path, COUNT * sizeof(uint16_t), NULL);
        } else {
            f[op].input = malloc(COUNT * sizeof(uint16_t));
            CHECK(f[op].input);
            CHECK(!fixed_prefill_encode_rows(hidden, ROWS, WIDTH, f[op].in, f[op].input));
        }
        struct rms_hvx_audit audit;
        audit.estimate = malloc(COUNT * sizeof *audit.estimate);
        audit.fractional = malloc(COUNT * sizeof *audit.fractional);
        audit.candidate = malloc(COUNT * sizeof *audit.candidate);
        audit.safe = malloc(COUNT * sizeof *audit.safe);
        CHECK(f[op].control && f[op].hvx && audit.estimate && audit.fractional &&
              audit.candidate && audit.safe);
        control(&f[op]);
        reduce(&f[op]);
        size_t first;
        CHECK(!differences(f[op].control, f[op].expected, &first));
        rms_hvx_audit = &audit;
        const size_t fallback = rms_hvx_output(f[op].input, ROWS, WIDTH, f[op].in, f[op].out,
            f[op].gamma, f[op].bias, f[op].roots, f[op].gamma_f, f[op].bias_f, f[op].hvx);
        rms_hvx_audit = NULL;
        CHECK(!differences(f[op].hvx, f[op].expected, &first));
        size_t unsafe = 0, unsafe_needed = 0, safe_bad = 0, outside = 0, low = 0, high = 0;
        size_t conversion_not_floor = 0;
        double max_estimate_error = 0;
        for (size_t at = 0; at < COUNT; ++at) {
            const size_t row = at / WIDTH, i = at % WIDTH;
            const float estimate = audit.estimate[at], frac = audit.fractional[at];
            const int32_t code = audit.candidate[at];
            CHECK(code >= 0 && code <= 65535 && isfinite(estimate) && isfinite(frac));
            const double input = ((double)f[op].input[at] + f[op].in.offset) * f[op].in.scale;
            const double value = input / f[op].roots[row] * f[op].gamma[i] + f[op].bias[i];
            const double exact_estimate = value / f[op].out.scale - f[op].out.offset;
            const double error = fabs((double)estimate - exact_estimate);
            if (error > max_estimate_error) max_estimate_error = error;
            if (estimate >= 0 && estimate < 65535 && code != (int32_t)estimate) ++conversion_not_floor;
            if (audit.safe[at]) {
                safe_bad += (size_t)(code != f[op].control[at]);
            } else {
                ++unsafe;
                unsafe_needed += (size_t)(code != f[op].control[at]);
                if (!(estimate > 0 && estimate < 65535)) ++outside;
                else if (!(frac > 0.125f)) ++low;
                else if (!(frac < 0.875f)) ++high;
                else CHECK(0);
            }
        }
        CHECK(unsafe == fallback && outside + low + high == fallback && !safe_bad);
        CHECK(fprintf(report, "audit op=rms%zu codes=%u fallback=%zu outside=%zu low=%zu high=%zu "
                      "needed=%zu safe_bad=%zu conversion_not_floor=%zu max_estimate_error=%.17g\n",
                      op + 1, COUNT, fallback, outside, low, high, unsafe_needed, safe_bad,
                      conversion_not_floor, max_estimate_error) > 0);
        CHECK(!fflush(report));
        free(audit.safe); free(audit.candidate); free(audit.fractional); free(audit.estimate);
        free(f[op].expected); free(f[op].hvx); free(f[op].control); free(f[op].input);
    }
    CHECK(fprintf(report, "HVX_AUDIT status=0\n") > 0);
    free(f); free((void *)hidden); free((void *)profile);
    return fclose(report) ? 1 : 0;
}
