#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "INPUT_DOMAIN FAIL line=%d: %s\n", __LINE__, #x); exit(1); } } while (0)

#if defined(__HVX__) && defined(FIXED_INPUT_DOMAIN_AUDIT)
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
static unsigned sub_calls, checked_blocks;
static const float *audit_input;
static void audit_operands(HVX_Vector a, HVX_Vector b, int op) {
    float av[32] __attribute__((aligned(128))), bv[32] __attribute__((aligned(128)));
    memcpy(av, &a, sizeof av); memcpy(bv, &b, sizeof bv);
    for (unsigned i = 0; i < 32; ++i) {
        CHECK(isfinite(av[i]) && isfinite(bv[i]));
        CHECK(fabs((double)av[i]) < 0x1p70 && fabs((double)bv[i]) < 0x1p70);
        double exact = op == 0 ? (double)av[i] - bv[i] :
                       op == 1 ? (double)av[i] + bv[i] : (double)av[i] * bv[i];
        CHECK(isfinite(exact) && fabs(exact) < 0x1p72);
    }
    if (op == 0) {
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_DYNAMIC_GUARD
        const unsigned per_block = 5;
#else
        const unsigned per_block = 2;
#endif
        if (sub_calls++ % per_block == 0) {
            for (unsigned i = 0; i < 32; ++i) {
                const float x = audit_input[32 * checked_blocks + i];
                const float ax = fabsf(x);
                const float sanitized = ax == 0 || (ax >= 0x1p-32f && ax <= 0x1p32f) ? x : 0;
                CHECK(!memcmp(&av[i], &sanitized, sizeof(float)));
                CHECK(fabsf(bv[i]) <= 0x1p32f);
            }
            ++checked_blocks;
        }
    }
}
static HVX_Vector audit_sub(HVX_Vector a, HVX_Vector b) {
    audit_operands(a, b, 0); return Q6_Vqf32_vsub_VsfVsf(a, b);
}
static HVX_Vector audit_add(HVX_Vector a, HVX_Vector b) {
    audit_operands(a, b, 1); return Q6_Vqf32_vadd_VsfVsf(a, b);
}
static HVX_Vector audit_mul(HVX_Vector a, HVX_Vector b) {
    audit_operands(a, b, 2); return Q6_Vqf32_vmpy_VsfVsf(a, b);
}
#undef Q6_Vqf32_vsub_VsfVsf
#undef Q6_Vqf32_vadd_VsfVsf
#undef Q6_Vqf32_vmpy_VsfVsf
#define Q6_Vqf32_vsub_VsfVsf(a,b) audit_sub((a),(b))
#define Q6_Vqf32_vadd_VsfVsf(a,b) audit_add((a),(b))
#define Q6_Vqf32_vmpy_VsfVsf(a,b) audit_mul((a),(b))
#endif
#include "fixed_kernels.c"

enum { N = 257 };
static float input[N + 32] __attribute__((aligned(128)));
static uint16_t actual[N + 32] __attribute__((aligned(128)));
static unsigned cases, codes, eligible_cases, rejected_cases;
static uint32_t random_state = 0x85501234;

static void compare(const float *x, size_t n, struct fixed_input_range range) {
    const float inv = (float)(65535.0 / (double)range.span);
    const float al = fabsf(range.low);
    const int eligible = inv >= 0x1p-32f && inv <= 0x1p32f &&
                         (al == 0 || (al >= 0x1p-32f && al <= 0x1p32f));
#if defined(__HVX__) && defined(FIXED_INPUT_DOMAIN_AUDIT)
    sub_calls = checked_blocks = 0; audit_input = x;
#endif
    actual[n] = 0xabcd;
    fixed_input_encode_finite(x, n, range, (struct fixed_encoding){1, 0}, actual);
    for (size_t i = 0; i < n; ++i) {
        /* Independent Oracle: do not call encode_host_input, which shares HVX. */
        double code = floor(65535.0 * ((double)x[i] - (double)range.low) / (double)range.span + 0.5);
        const uint16_t expected = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
        if (expected != actual[i]) {
            fprintf(stderr, "case=%u lane=%zu x=%a low=%a span=%a expected=%u actual=%u\n",
                    cases, i, (double)x[i], (double)range.low, (double)range.span, expected, actual[i]);
            exit(1);
        }
    }
    CHECK(actual[n] == 0xabcd);
#if defined(__HVX__) && defined(FIXED_INPUT_DOMAIN_AUDIT)
    CHECK(checked_blocks == (eligible ? n / 32 : 0));
#endif
    ++cases; codes += (unsigned)n;
    if (eligible) ++eligible_cases; else ++rejected_cases;
}

int main(int argc, char **argv) {
    CHECK(argc == 1 || argc == 2);
    const struct fixed_input_range ranges[] = {
        {0, 65535}, {-0.0f, 65535}, {-1, 65535}, {1, 65535},
        {-0x1p32f, 65535.0f * 0x1p-32f}, {0x1p32f, 65535.0f * 0x1p-32f},
        {-0x1p-32f, 65535.0f * 0x1p32f}, {0x1p-32f, 65535.0f * 0x1p32f},
        {-FLT_MAX, FLT_MAX}, {FLT_MAX, FLT_MAX}, {0, FLT_MAX},
        {0, FLT_MIN}, {0, 0x1p-149f}, {-FLT_MIN, 1}, {0x1p-149f, 1},
        {-0x1p33f, 65535}, {-0x1p-33f, 65535},
        {0, 65535.0f * 0x1p33f}, {0, 65535.0f * 0x1p-33f},
        {-0x1p-32f, 65535.0f * 0x1p-32f}, {-128, 2048}
    };
    const float edge[] = {0, -0.0f, FLT_MAX, -FLT_MAX, FLT_MIN, -FLT_MIN,
        0x1p-149f, -0x1p-149f, 0x1p-32f, -0x1p-32f, 0x1p32f, -0x1p32f,
        0x1p-33f, -0x1p-33f, 0x1p33f, -0x1p33f, 0.5f, -0.5f, 1, -1};
    for (size_t r = 0; r < sizeof ranges / sizeof ranges[0]; ++r) {
        for (size_t i = 0; i < N + 32; ++i) input[i] = edge[i % (sizeof edge / sizeof edge[0])];
        input[20] = ranges[r].low;
        input[21] = nextafterf(ranges[r].low, 0);
        input[22] = nextafterf(ranges[r].low, ranges[r].low > 0 ? -INFINITY : INFINITY);
        input[23] = nextafterf(0x1p-32f, 0);
        input[24] = nextafterf(0x1p-32f, INFINITY);
        input[25] = nextafterf(0x1p32f, 0);
        input[26] = nextafterf(0x1p32f, INFINITY);
        for (size_t n = 1; n <= 65; ++n) compare(input, n, ranges[r]);
        compare(input + 1, N, ranges[r]);
        for (size_t i = 0; i < N + 32; ++i) {
            random_state = random_state * 1664525u + 1013904223u;
            uint32_t bits = random_state;
            if ((bits & 0x7f800000u) == 0x7f800000u) bits ^= 0x00800000u;
            memcpy(input + i, &bits, sizeof bits);
        }
        compare(input, N, ranges[r]);
    }
    const struct fixed_encoding enc[] = {{0.03349481150507927, -3852}, {0x1p-120, -32768},
        {0x1p100, -32768}, {0x1p-32, 0}, {1, -65535}};
    for (size_t e = 0; e < sizeof enc / sizeof enc[0]; ++e) {
        struct fixed_input_range range;
        CHECK(!fixed_input_range_prepare(enc[e], &range));
        for (size_t i = 0; i < N; ++i) {
            input[i] = (float)((double)range.low + ((double)i + 0.5) * (double)range.span / 65535.0);
            if (i % 3 == 1) input[i] = nextafterf(input[i], INFINITY);
            if (i % 3 == 2) input[i] = nextafterf(input[i], -INFINITY);
        }
        compare(input, N, range);
    }
    for (size_t i = 0; i < N; ++i) { input[i] = 0; actual[i] = 1234; }
    input[N - 1] = NAN;
    CHECK(fixed_encode_host_input_hvx(input, N, enc[0], actual) == -1);
    for (size_t i = 0; i < N; ++i) CHECK(actual[i] == 1234);
    CHECK(eligible_cases && rejected_cases);
    char report_line[256];
    const int length = snprintf(report_line, sizeof report_line,
           "INPUT_DOMAIN PASS cases=%u codes=%u eligible=%u rejected=%u hvx=%d audit=%d\n",
           cases, codes, eligible_cases, rejected_cases,
#ifdef __HVX__
           1,
#else
           0,
#endif
#ifdef FIXED_INPUT_DOMAIN_AUDIT
           1
#else
           0
#endif
    );
    CHECK(length > 0 && (size_t)length < sizeof report_line);
    if (argc == 2) {
        FILE *report = fopen(argv[1], "wb");
        CHECK(report != NULL);
        const size_t written = fwrite(report_line, 1, (size_t)length, report);
        const int closed = fclose(report);
        CHECK(written == (size_t)length && closed == 0);
    }
    fputs(report_line, stdout);
    return 0;
}
