/* Include the implementation to test its private eligibility gate directly. */
#include "../../../src/fixed/dsp/fixed_prefill.c"

#include <stdio.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "domain check failed line=%d: %s\n", __LINE__, #c); exit(1); } } while (0)

static uint16_t input[HIDDEN] __attribute__((aligned(128)));
static uint16_t actual[HIDDEN] __attribute__((aligned(128)));
static uint16_t expected[HIDDEN] __attribute__((aligned(128)));
static double gamma[HIDDEN], bias[HIDDEN];
static float gf[HIDDEN] __attribute__((aligned(128)));
static float bf[HIDDEN] __attribute__((aligned(128)));
static unsigned cases;

static void check_case(const char *name, struct fixed_encoding in,
                       struct fixed_encoding out, double epsilon, int params_legal) {
    for (size_t i = 0; i < HIDDEN; ++i) {
        gf[i] = (float)gamma[i];
#ifdef DECODER_BLOCK_FIXED_T512_RMS_CENTERED
        bf[i] = (float)(bias[i] / out.scale);
#else
        bf[i] = (float)(bias[i] / out.scale - out.offset);
#endif
    }
    struct fixed_prefill_rms_work work = {input, gamma, bias, gf, bf, in, out, epsilon, actual};
#if defined(__HVX__)
    if (rms_normal_params(&work) != params_legal) {
        fprintf(stderr, "domain eligibility mismatch %s bias=%.17g bf=%.9g expected=%d\n",
                name, bias[0], (double)bf[0], params_legal);
        exit(1);
    }
#else
    (void)params_legal;
#endif
    CHECK(!fixed_rmsnorm(input, in, gamma, bias, HIDDEN, epsilon, out, expected));
    CHECK(!fixed_prefill_rms_part(&work, 0, 1));
    for (size_t i = 0; i < HIDDEN; ++i) {
        if (actual[i] != expected[i]) {
            fprintf(stderr, "RMS domain mismatch %s lane=%zu actual=%u expected=%u\n",
                    name, i, actual[i], expected[i]);
            exit(1);
        }
    }
    ++cases;
}

static void fill(uint16_t x, double g, double b) {
    for (size_t i = 0; i < HIDDEN; ++i) {
        input[i] = x; gamma[i] = g; bias[i] = b;
    }
}

int main(int argc, char **argv) {
    CHECK(argc == 1 || argc == 2);
    const struct fixed_encoding unit = {1, 0}, centered = {1, -30000};
    fill(65535, 1.001e-37, 0);
    check_case("R7 first multiply overflow", unit, (struct fixed_encoding){1e-40, -30000}, 1e-6, 0);
    CHECK(expected[0] == 31001);
    fill(65535, -1.001e-37, 0);
    check_case("R7 negative gamma", unit, (struct fixed_encoding){1e-40, -30000}, 1e-6, 0);
    fill(65535, 0x1p100, -0x1p100);
    check_case("second multiply and cancellation", unit, unit, 1e-6, 0);
    fill(1, 4194304.3, -4194182.338635785);
    check_case("cancellation", unit, unit, 1e-5, 1);
    fill(1, 0x1p-150, 0);
    check_case("gamma rounds to zero", unit, centered, 1e-6, 0);
    fill(1, 0x1p-140, 0);
    check_case("subnormal gamma", unit, centered, 1e-6, 0);
    fill(0, 1, -0x1p-150);
    check_case("bias rounds to zero and original offset rounding", unit, centered, 1e-6, 0);
    fill(1, 1, 0x1p-140);
    check_case("subnormal bias", unit, unit, 1e-6, 0);
    fill(65535, 1, 0);
    check_case("large row scale", unit, (struct fixed_encoding){0x1p-120, -30000}, 1e-6, 1);
    check_case("small row scale", unit, (struct fixed_encoding){0x1p120, -30000}, 1e-6, 1);
    check_case("subnormal row scale", unit, (struct fixed_encoding){0x1p128, -30000}, 1e-6, 1);
    fill(1, 1, 0);
    check_case("reduction underflow", (struct fixed_encoding){0x1p-520, 0}, unit, 0x1p-1000, 0);
    fill(0, 0, 0);
    check_case("zero", unit, centered, 1e-6, 1);
    /* Exact negative integers and neighbors, both saturation thresholds/signs. */
    const double edges[] = {-30001, -30000, -29999, -2, -1, 0, 1, 35534, 35535, 35536};
    for (size_t e = 0; e < sizeof edges / sizeof edges[0]; ++e) {
        int neighbor_legal = edges[e] != 0;
#ifndef DECODER_BLOCK_FIXED_T512_RMS_CENTERED
        /* Preparing bias + K can leave a tiny nonzero cancellation residual. */
        if (edges[e] == -30000) neighbor_legal = 0;
#endif
        fill(0, 0, edges[e]);
        check_case("integer", unit, centered, 1, 1);
        fill(0, 0, nextafter(edges[e], -INFINITY));
        check_case("below integer", unit, centered, 1, neighbor_legal);
        fill(0, 0, nextafter(edges[e], INFINITY));
        check_case("above integer", unit, centered, 1, neighbor_legal);
    }
    for (int sign = -1; sign <= 1; sign += 2) {
        fill(32769, sign * 0x1p-32, 0);
        check_case("lower product domain", (struct fixed_encoding){1, -32768},
                   (struct fixed_encoding){0x1p32, -30000}, 1e-6, 1);
        fill(0, sign * 0x1p32, -sign * 0x1p32);
        check_case("upper product domain", (struct fixed_encoding){1, -65535},
                   (struct fixed_encoding){0x1p-32, -30000}, 1e-6, 0);
    }
    printf("RMS_DOMAIN_UNIT PASS cases=%u codes=%u target_hvx=%d\n", cases, cases * HIDDEN,
#ifdef __HVX__
           1
#else
           0
#endif
    );
    if (argc == 2) {
        FILE *report = fopen(argv[1], "wb");
        CHECK(report != NULL);
        const int written = fprintf(report,
            "RMS_DOMAIN_UNIT PASS cases=%u codes=%u mismatched=0 centered=%d target_hvx=%d\n",
            cases, cases * HIDDEN,
#ifdef DECODER_BLOCK_FIXED_T512_RMS_CENTERED
            1,
#else
            0,
#endif
#ifdef __HVX__
            1
#else
            0
#endif
        );
        const int closed = fclose(report);
        CHECK(written > 0 && closed == 0);
    }
    return 0;
}
