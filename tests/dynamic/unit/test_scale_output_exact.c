// hexagon-sim test: the exact HVX tail must reproduce the scalar FP32 tail bit for bit, including the
// finiteness flag. The scalar path reads INT64 sums, the vector path the equal INT32 plane.
#include "kernels.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { MAXN = 4864 };
static int64_t s64[MAXN] __attribute__((aligned(128)));
static int32_t s32[MAXN] __attribute__((aligned(128)));
static float d[MAXN] __attribute__((aligned(128)));
static float want[MAXN] __attribute__((aligned(128)));
static float got[MAXN] __attribute__((aligned(128)));
static uint32_t state = 0x9E3779B9u;
static int cases, failed;

static uint32_t next_random(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static float bits2f(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static uint32_t f2bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

static void set_sum(int i, int32_t v) { s32[i] = v; s64[i] = v; }

static void compare(const char *name, int n, float a_scale) {
    memset(want, 0xAA, sizeof(want));
    memset(got, 0x55, sizeof(got));
    decoder_scale_output(s64, d, a_scale, n, want);
    int bad_want = 0;
    for (int i = 0; i < n; ++i) bad_want |= !isfinite(want[i]);
    const int bad_got = decoder_scale_output_hvx(s32, d, a_scale, n, got);
    ++cases;
    if (bad_want == bad_got && !memcmp(want, got, (size_t)n * sizeof(float))) return;
    ++failed;
    for (int i = 0; i < n; ++i)
        if (f2bits(want[i]) != f2bits(got[i])) {
            printf("FAIL %s n=%d i=%d want=%08x got=%08x s=%d d=%.9g a=%.9g\n", name, n, i,
                   (unsigned)f2bits(want[i]), (unsigned)f2bits(got[i]), (int)s32[i], d[i], a_scale);
            break;
        }
    if (bad_want != bad_got) printf("FAIL %s n=%d finiteness want=%d got=%d\n", name, n, bad_want, bad_got);
}

// Modular inverse of an odd value modulo 2^32.
static uint32_t inv_odd(uint32_t a) {
    uint32_t x = a;
    for (int i = 0; i < 5; ++i) x *= 2u - a * x;
    return x;
}

// Significands whose product with `mid` lands on an RNE tie (guard set, sticky clear) with an odd
// truncated significand: a rounding decision that changes the output bits.
static int tie_significands(uint32_t mid, uint32_t *out, int max) {
    int t = 0;
    uint32_t odd = mid;
    while (!(odd & 1u)) { odd >>= 1; ++t; }
    if (t > 23) return 0;
    const uint32_t mod = 1u << (24 - t);
    const uint32_t r = (uint32_t)(((uint64_t)(1u << (23 - t)) * inv_odd(odd)) & (mod - 1u));
    int found = 0;
    for (uint32_t j = 0; j < (1u << t) && found < max; ++j) {
        const uint32_t mx = r + j * mod;
        if (mx < (1u << 23) || mx >= (1u << 24)) continue;
        const uint64_t p = (uint64_t)mx * mid;
        if (p < ((uint64_t)1 << 47)) continue;
        if (((p >> 23) & 1u) != 1u || (p & 0x7FFFFFu) != 0u) continue;
        if (!((p >> 24) & 1u)) continue;
        out[found++] = mx;
    }
    return found;
}

// A significand whose product with `mid` truncates to 0xFFFFFF with the guard set, so rounding carries.
static int carry_significand(uint32_t mid, uint32_t *out) {
    const uint64_t lo = 0x7FFFFFC00000ull, hi = 0x7FFFFFFFFFFFull;
    for (uint64_t mx = (lo + mid - 1) / mid; mx <= hi / mid; ++mx)
        if (mx >= (1u << 23) && mx < (1u << 24)) { *out = (uint32_t)mx; return 1; }
    return 0;
}

static float with_significand(uint32_t mx, int exponent) {
    return bits2f(((uint32_t)exponent << 23) | (mx & 0x7FFFFFu));
}

int main(void) {
    static const int widths[] = {32, 128, 896, 4864};
    for (unsigned w = 0; w < sizeof(widths) / sizeof(widths[0]); ++w) {
        const int n = widths[w];
        // 1) random sums and scales at several magnitudes
        for (int rep = 0; rep < 6; ++rep) {
            for (int i = 0; i < n; ++i) {
                set_sum(i, (int32_t)next_random());
                d[i] = bits2f((next_random() & 0x807FFFFFu) | ((next_random() % 60 + 60) << 23));
            }
            compare("random", n, bits2f((next_random() & 0x807FFFFFu) | ((next_random() % 40 + 90) << 23)));
        }
        // 2) extremes of the sum plane and of the scales
        for (int i = 0; i < n; ++i) {
            set_sum(i, i % 4 == 0 ? 0 : i % 4 == 1 ? 1 : i % 4 == 2 ? INT32_MAX : INT32_MIN);
            d[i] = (i % 3 == 0) ? 0.0f : (i % 3 == 1) ? 1e-30f : 3.4e38f;
        }
        compare("extremes", n, 1.0f);
        compare("extremes-small", n, 1e-30f);
        // 3) gradual underflow: a normal product can become a non-zero subnormal, and the
        // half-min-subnormal boundary must round to even rather than being flushed wholesale.
        for (int i = 0; i < n; ++i) {
            set_sum(i, 1);
            d[i] = bits2f(0x00800000u);  // smallest normal
        }
        compare("normal-to-subnormal", n, 0.5f);  // 2^-126 * 2^-1 = 2^-127
        for (int i = 0; i < n; ++i)
            d[i] = bits2f(i % 2 ? 0x00800001u : 0x00800000u);
        compare("subnormal-round-boundary", n, bits2f(0x33800000u));  // 2^-24
        // 3) a non-finite product must raise the same flag on both paths
        for (int i = 0; i < n; ++i) { set_sum(i, 1 << 20); d[i] = 1.0f; }
        compare("infinite", n, bits2f(0x7F800000u));
        // 4) an RNE tie in p1 = d * a_scale, and in y = t1 * p1
        const float a_scale = with_significand(0xC00000u, 127);  // 1.5
        const uint32_t a_mid = 0xC00000u;
        uint32_t ties[8];
        const int tie_count = tie_significands(a_mid, ties, 8);
        for (int i = 0; i < n; ++i) { set_sum(i, 1 << 22); d[i] = 0.5f; }
        for (int k = 0; k < tie_count && k < n; ++k) d[k] = with_significand(ties[k], 120);
        compare("p1-tie", n, a_scale);
        // 5) a rounding carry in p1: the window in P is 2^22 wide, so it only exists for some mid values
        static const uint32_t carry_mids[] = {0x800001u, 0x9ABCDEu, 0xB00001u, 0xC00001u, 0xD3C3C5u,
                                              0xAAAAAABu, 0xFFFFFFu, 0x800003u};
        int carry_cases = 0;
        for (unsigned m = 0; m < sizeof(carry_mids) / sizeof(carry_mids[0]) && !carry_cases; ++m) {
            uint32_t carry = 0;
            if (!carry_significand(carry_mids[m], &carry)) continue;
            for (int i = 0; i < n; ++i) { set_sum(i, 1 << 22); d[i] = 0.5f; }
            d[0] = with_significand(carry, 120);
            compare("p1-carry", n, with_significand(carry_mids[m], 127));
            ++carry_cases;
        }
        if (!carry_cases) { printf("FAIL no carry case could be built\n"); ++failed; }
        printf("width=%d ties=%d carry=%d\n", n, tie_count, carry_cases);
    }
    printf("scale_exact cases=%d failed=%d\n", cases, failed);
    return failed != 0;
}
