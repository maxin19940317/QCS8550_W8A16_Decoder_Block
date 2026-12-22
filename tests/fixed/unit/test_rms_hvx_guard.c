#include "fixed_kernels.h"
#include "fixed_prefill_kernels.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum { HIDDEN = 896 };
static size_t rows_checked, codes_checked;

static void run_rms_case(const uint16_t *x, const double *gamma, const double *bias,
                         struct fixed_encoding in, struct fixed_encoding out, double eps) {
    float gamma_f[HIDDEN] __attribute__((aligned(128)));
    float bias_f[HIDDEN] __attribute__((aligned(128)));
    uint16_t actual[HIDDEN] __attribute__((aligned(128)));
    uint16_t expected[HIDDEN] __attribute__((aligned(128)));
    for (size_t i = 0; i < HIDDEN; ++i) {
        gamma_f[i] = (float)gamma[i];
#ifdef DECODER_BLOCK_FIXED_T512_RMS_CENTERED
        bias_f[i] = (float)(bias[i] / out.scale);
#else
        bias_f[i] = (float)(bias[i] / out.scale - out.offset);
#endif
    }
    memset(actual, 0x5a, sizeof(actual));
    memset(expected, 0xa5, sizeof(expected));
    CHECK(fixed_rmsnorm(x, in, gamma, bias, HIDDEN, eps, out, expected) == 0);
    const struct fixed_prefill_rms_work work = {x, gamma, bias, gamma_f, bias_f, in, out, eps, actual};
    CHECK(fixed_prefill_rms_part(&work, 0, 1) == 0);
    for (size_t i = 0; i < HIDDEN; ++i) {
        if (actual[i] != expected[i]) {
            fprintf(stderr, "RMS mismatch at i=%zu actual=%u expected=%u\n", i, actual[i], expected[i]);
            exit(1);
        }
    }
    ++rows_checked;
    codes_checked += HIDDEN;
}

static uint32_t random_state = 8550;
static uint32_t next_random(void) {
    random_state ^= random_state << 13;
    random_state ^= random_state >> 17;
    random_state ^= random_state << 5;
    return random_state;
}

static void test_integer_boundaries(void) {
    const struct fixed_encoding in = {0.026809655129909515, -3848};
    const struct fixed_encoding out = {0.000702570891007781, -26969};
    const double epsilon = 9.999999974752427e-7;
    uint16_t x[HIDDEN] __attribute__((aligned(128)));
    double gamma[HIDDEN], bias[HIDDEN];
    for (size_t row = 0; row < 128; ++row) {
        double sum = 0;
        for (size_t i = 0; i < HIDDEN; ++i) {
            x[i] = (uint16_t)next_random();
            const double value = ((double)x[i] + in.offset) * in.scale;
            sum += value * value;
        }
        const double root = sqrt(sum / HIDDEN + epsilon);
        for (size_t i = 0; i < HIDDEN; ++i) {
            const double value = ((double)x[i] + in.offset) * in.scale;
            bias[i] = i % 5 == 0 ? 0.25 : 0;
            const double target = (double)(next_random() % 68000) - 1000 +
                                  (i % 3 == 0 ? 0.5 : 0.0);
            gamma[i] = value == 0 ? 1 : ((target + out.offset) * out.scale - bias[i]) / (value / root);
            if (i % 3 == 1) gamma[i] = nextafter(gamma[i], INFINITY);
            if (i % 3 == 2) gamma[i] = nextafter(gamma[i], -INFINITY);
        }
        run_rms_case(x, gamma, bias, in, out, epsilon);
    }
}

int main(void) {
    uint16_t x[HIDDEN] __attribute__((aligned(128)));
    double gamma[HIDDEN], bias[HIDDEN];

    /* 1. R3-P1-02 catastrophic cancellation counterexample: must match oracle 100, never 101 */
    for (size_t i = 0; i < HIDDEN; ++i) {
        x[i] = 1;
        gamma[i] = 4194304.3;
        bias[i] = -4194182.338635785;
    }
    run_rms_case(x, gamma, bias, (struct fixed_encoding){1.0, 0}, (struct fixed_encoding){1.0, 0}, 1e-5);

    /* 2. All-zero and all-65535 rows with negative gamma and two-sided saturation */
    for (size_t i = 0; i < HIDDEN; ++i) {
        x[i] = 0;
        gamma[i] = (i & 1) ? -2.5 : 3.25;
        bias[i] = (i % 3 == 0) ? -1000.0 : (i % 3 == 1) ? 1000.0 : 0.0123;
    }
    run_rms_case(x, gamma, bias, (struct fixed_encoding){1e-4, -32768}, (struct fixed_encoding){2e-4, -10000}, 1e-6);

    for (size_t i = 0; i < HIDDEN; ++i) x[i] = 65535;
    run_rms_case(x, gamma, bias, (struct fixed_encoding){1e-4, -32768}, (struct fixed_encoding){2e-4, -10000}, 1e-6);

    /* 3. Near-integer boundary values inside normal magnitude domain */
    for (size_t i = 0; i < HIDDEN; ++i) {
        x[i] = (uint16_t)((i * 73) & 65535);
        gamma[i] = 0.5 + 0.001 * (double)(i % 97) * ((i & 1) ? -1.0 : 1.0);
        bias[i] = -0.1 + 0.0007 * (double)(i % 53);
    }
    run_rms_case(x, gamma, bias, (struct fixed_encoding){0.00015, -32000}, (struct fixed_encoding){0.00012, -30000}, 1e-6);

    /* 4. R6-P1-02: exact fallback must use the original sequential Binary64 root. */
    for (size_t i = 0; i < HIDDEN; ++i) {
        x[i] = 10000;
        gamma[i] = 32.190000000379463;
        bias[i] = 0;
    }
    run_rms_case(x, gamma, bias, (struct fixed_encoding){0.0334948, -3852},
                 (struct fixed_encoding){0.001073, -28632}, 1e-6);

    /* 5. Outside the proven normal-reduction domain, use the original whole-row Oracle. */
    run_rms_case(x, gamma, bias, (struct fixed_encoding){0x1p-520, -3852},
                 (struct fixed_encoding){0.001073, -28632}, 1e-300);

    /* 6. R3-P2-05 ADD_HVX out.offset = INT32_MIN fallback (must not UB or wrap) */
    uint16_t a[128] __attribute__((aligned(128))), b[128] __attribute__((aligned(128))), y[128] __attribute__((aligned(128)));
    for (size_t i = 0; i < 128; ++i) { a[i] = (uint16_t)(i * 511); b[i] = (uint16_t)(65535 - i * 401); }
    fixed_add(a, (struct fixed_encoding){1e-3, -32768}, b, (struct fixed_encoding){1e-3, -32768},
              128, 128, (struct fixed_encoding){2e-3, INT32_MIN}, y);
    for (size_t i = 0; i < 128; ++i) CHECK(y[i] == 65535);

    test_integer_boundaries();
    printf("RMS_HVX_GUARD_AND_ADD_UNIT PASS rows=%zu codes=%zu\n", rows_checked, codes_checked);
    return 0;
}
