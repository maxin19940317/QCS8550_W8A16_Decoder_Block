// hexagon-sim test: the exact HVX residual add must reproduce the scalar `y += r` loop bit for bit,
// including the finiteness decision and the untouched-buffer contract for non-finite inputs.
#include "exact_fp32.h"
#include "exact_fp32.h"
#include "kernels.h"
#include "prefill_prepare.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { MAXN = 896 };
static float y[MAXN] __attribute__((aligned(128)));
static float r[MAXN] __attribute__((aligned(128)));
static float want[MAXN] __attribute__((aligned(128)));
static float keep[MAXN] __attribute__((aligned(128)));
static uint32_t state = 0x1234ABCDu;
static int cases, failed;

static uint32_t next_random(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static float bits2f(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static uint32_t f2bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

static int check_input_finite(void) {
    static const int offsets[] = {0, 1, 31};
    static const int lengths[] = {8, 70};
    const float invalid[] = {NAN, INFINITY, -INFINITY};
    int total = 0, failures = 0;
    for (unsigned o = 0; o < sizeof(offsets) / sizeof(offsets[0]); ++o)
        for (unsigned l = 0; l < sizeof(lengths) / sizeof(lengths[0]); ++l) {
            float *x = y + offsets[o];
            const int n = lengths[l], at[] = {0, n > 32 ? 32 : n / 2, n - 1};
            for (int i = 0; i < n; ++i)
                x[i] = bits2f(i % 2 ? 0x7f7fffffu : 0x80000001u);
            for (int test = 0; test < 4; ++test) {
                const int i = test ? at[test - 1] : 0;
                const float saved = x[i];
                if (test) x[i] = invalid[test - 1];
                int want_finite = 1;
                for (int j = 0; j < n; ++j) want_finite &= isfinite(x[j]) != 0;
                failures += decoder_block_input_finite_hvx(x, n) != want_finite;
                ++total;
                x[i] = saved;
            }
        }
    printf("input_finite cases=%d failed=%d\n", total, failures);
    return failures;
}

// The production scalar loop: it stops at the first non-finite element, so only that prefix is written.
static int scalar_residual(float *dst, const float *a, const float *b, int n, int *written) {
    for (int i = 0; i < n; ++i) {
        dst[i] = a[i] + b[i];
        if (!isfinite(dst[i])) {
            *written = i + 1;
            return 1;
        }
    }
    *written = n;
    return 0;
}

static void compare(const char *name, int n) {
    ++cases;
    memcpy(want, y, (size_t)n * sizeof(float));
    int written = 0;
    const int bad_want = scalar_residual(want, y, r, n, &written);
    memcpy(keep, y, (size_t)n * sizeof(float));
    const int bad_got = decoder_residual_add_hvx(y, r, n);
    if (bad_got < 0) {  // a non-finite input must leave the row untouched
        int input_bad = 0;
        for (int i = 0; i < n; ++i)
            input_bad |= ((f2bits(keep[i]) & 0x7F800000u) == 0x7F800000u) ||
                         ((f2bits(r[i]) & 0x7F800000u) == 0x7F800000u);
        if (!input_bad || memcmp(keep, y, (size_t)n * sizeof(float))) {
            printf("FAIL %s n=%d rejected a finite row or wrote to it\n", name, n);
            ++failed;
        }
        return;
    }
    // The vector path writes the whole row before reporting; the scalar path stops at the first
    // non-finite element. Only the prefix the scalar path wrote is comparable, and the flag must match.
    if (bad_want == bad_got && !memcmp(want, y, (size_t)written * sizeof(float))) return;
    ++failed;
    for (int i = 0; i < written; ++i)
        if (f2bits(want[i]) != f2bits(y[i])) {
            printf("FAIL %s n=%d i=%d want=%08x got=%08x a=%.9g b=%.9g\n", name, n, i,
                   (unsigned)f2bits(want[i]), (unsigned)f2bits(y[i]), keep[i], r[i]);
            break;
        }
    if (bad_want != bad_got) printf("FAIL %s n=%d finiteness want=%d got=%d\n", name, n, bad_want, bad_got);
}

static float with_significand(uint32_t m, int exponent) {
    return bits2f(((uint32_t)exponent << 23) | (m & 0x7FFFFFu));
}

int main(void) {
    static const int widths[] = {32, 128, 896};
    for (unsigned w = 0; w < sizeof(widths) / sizeof(widths[0]); ++w) {
        const int n = widths[w];
        // 1) random pairs at several magnitudes
        for (int rep = 0; rep < 6; ++rep) {
            for (int i = 0; i < n; ++i) {
                y[i] = bits2f((next_random() & 0x807FFFFFu) | ((next_random() % 80 + 60) << 23));
                r[i] = bits2f((next_random() & 0x807FFFFFu) | ((next_random() % 80 + 60) << 23));
            }
            compare("random", n);
        }
        // 2) exact and near cancellation
        for (int i = 0; i < n; ++i) {
            const float x = bits2f((next_random() & 0x7FFFFFFFu) | ((next_random() % 60 + 80) << 23));
            y[i] = x;
            r[i] = -x;
        }
        compare("cancel-exact", n);
        for (int i = 0; i < n; ++i) {
            const float x = bits2f((next_random() & 0x7FFFFFFFu) | ((next_random() % 60 + 80) << 23));
            y[i] = x;
            r[i] = bits2f(f2bits(-x) + (i % 3) - 1);  // one ULP either side of exact cancellation
        }
        compare("cancel-near", n);
        // 3) signed zeros
        for (int i = 0; i < n; ++i) {
            const uint32_t sign = (i % 4 == 3) ? 0x80000000u : 0u;
            y[i] = bits2f(sign | (i % 4 == 0 ? 0u : 0x3F800000u));
            r[i] = bits2f((i % 4 == 1 ? 0x80000000u : 0u) | (i % 4 == 2 ? 0u : 0x3F800000u));
        }
        compare("zeros", n);
        for (int i = 0; i < n; ++i) {
            static const uint32_t lhs[] = {0x00000000u, 0x80000000u, 0x80000000u};
            static const uint32_t rhs[] = {0x80000000u, 0x00000000u, 0x80000000u};
            y[i] = bits2f(lhs[i % 3]);
            r[i] = bits2f(rhs[i % 3]);
        }
        compare("zero-sign-rne", n);
        // 4) subnormal operands and subnormal results
        for (int i = 0; i < n; ++i) {
            y[i] = bits2f(1u + (next_random() % 0x7FFFFFu));               // subnormal
            r[i] = bits2f(1u + (next_random() % 0x7FFFFFu));               // subnormal
        }
        compare("subnormal-both", n);
        for (int i = 0; i < n; ++i) {
            y[i] = bits2f(0x00800000u + (next_random() % 0x1000u));        // just above the smallest normal
            r[i] = -bits2f(0x00800000u + (next_random() % 0x1000u));       // near cancellation into subnormals
        }
        compare("subnormal-result", n);
        // 5) rounding boundaries: exact ties at half an ULP of the larger operand
        for (int i = 0; i < n; ++i) {
            const uint32_t m = 0x800000u | (i % 2 ? 0u : 1u);               // even and odd significands
            y[i] = with_significand(m, 127);                                // 1.0 and 1.0 + 2^-23
            r[i] = (i % 3 == 0) ? bits2f(0x33800000u)                       // 2^-24, an exact tie
                                 : (i % 3 == 1) ? bits2f(0x33C00000u)       // 1.5 * 2^-24, above the tie
                                                : bits2f(0x33000000u);      // 2^-25, below the tie
        }
        compare("tie", n);
        // 6) the significand rounds up to 2^24, so the exponent has to take the carry
        for (int i = 0; i < n; ++i) {
            y[i] = with_significand(0xFFFFFFu, 127);                               // just below 2.0
            r[i] = (i % 2) ? bits2f(0x33800000u)                                   // 2^-24, an exact tie
                           : bits2f(0x33C00000u);                                  // 1.5 * 2^-24, above the tie
        }
        compare("carry", n);
        // 7) overflow to infinity
        for (int i = 0; i < n; ++i) {
            y[i] = (i % 2) ? bits2f(0x7F7FFFFFu) : bits2f(0x7F000000u);
            r[i] = (i % 2) ? bits2f(0x7F7FFFFFu) : bits2f(0x7F000000u);
        }
        compare("overflow", n);
        // 8) a non-finite input must be rejected without writing
        for (int i = 0; i < n; ++i) {
            y[i] = 1.0f;
            r[i] = (i == 5) ? bits2f(0x7F800000u) : 2.0f;
        }
        compare("nonfinite-input", n);
    }
    printf("residual_exact cases=%d failed=%d\n", cases, failed);
    return check_input_finite() != 0 || failed != 0;
}
