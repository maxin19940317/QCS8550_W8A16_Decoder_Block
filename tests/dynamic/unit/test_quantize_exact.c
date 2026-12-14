// hexagon-sim test: the exact HVX quantizer must reproduce the scalar FP32 path bit for bit.
// Both paths share the row preparation; only the multiply, clamp and rounding differ.
#include "kernels.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { MAXK = 4864 };
static float x[MAXK] __attribute__((aligned(128)));
static int16_t want[MAXK] __attribute__((aligned(128)));
static int16_t got[MAXK] __attribute__((aligned(128)));
static uint32_t state = 0x1234567u;
static int cases, failed;

static uint32_t next_random(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static float bits2f(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static uint32_t f2bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

static void compare(const char *name, int K) {
    const uint32_t amax_bits = decoder_quant_amax(x, K);
    float s1 = 0, s2 = 0;
    memset(want, 0xAA, sizeof(want));
    memset(got, 0x55, sizeof(got));
    decoder_quantize_values(x, amax_bits, K, want, &s1);
    decoder_quantize_values_exact_hvx(x, amax_bits, K, got, &s2);
    ++cases;
    if (f2bits(s1) == f2bits(s2) && !memcmp(want, got, (size_t)K * sizeof(int16_t))) return;
    ++failed;
    for (int i = 0; i < K; i++)
        if (want[i] != got[i]) {
            printf("FAIL %s K=%d amax=%08x i=%d want=%d got=%d x=%.9g\n",
                   name, K, (unsigned)amax_bits, i, want[i], got[i], x[i]);
            break;
        }
    if (f2bits(s1) != f2bits(s2)) printf("FAIL %s K=%d scale want=%.9g got=%.9g\n", name, K, s1, s2);
}

// Modular inverse of an odd value modulo 2^32 (Newton iteration).
static uint32_t inv_odd(uint32_t a) {
    uint32_t x = a;
    for (int i = 0; i < 5; i++) x *= 2u - a * x;
    return x;
}

// Rows whose product lands exactly on an RNE tie (guard set, sticky clear) with an odd truncated
// significand: m24 + 1 is the .5 boundary of the final rounding and m24 sits one unit below it, so
// the tie-to-even decision alone decides the int16 result. The significand is solved with a modular
// inverse instead of scanning 2^24 candidates.
static void rne_tie_rows(int K) {
    static const float starts[] = {1.0f, 3.7f, 100.0f, 0.03125f};
    int inserted = 0;
    for (unsigned s = 0; s < sizeof(starts) / sizeof(starts[0]) && inserted < 24; s++)
        for (int step = 0; step < 8192 && inserted < 24; step++) {
            const float amax = starts[s] * (1.0f + 0.000137f * (float)step);
            const float id = 1.0f / (amax / 32767.0f);
            const uint32_t id_bits = f2bits(id);
            const int eid = (int)((id_bits >> 23) & 0xFF);
            const uint32_t mid = (id_bits & 0x7FFFFFu) | 0x800000u;
            if (eid == 0 || eid == 255) continue;
            int t = 0;
            uint32_t odd = mid;
            while (!(odd & 1u)) { odd >>= 1; t++; }
            if (t > 23) continue;
            const uint32_t mod = 1u << (24 - t);
            const uint32_t r = (uint32_t)(((uint64_t)(1u << (23 - t)) * inv_odd(odd)) & (mod - 1u));
            const uint32_t tries = (1u << t) < 64u ? (1u << t) : 64u;
            for (uint32_t j = 0; j < tries; j++) {
                const uint32_t mx = r + j * mod;
                if (mx < (1u << 23) || mx >= (1u << 24)) continue;
                const uint64_t p = (uint64_t)mx * mid;
                if (p < ((uint64_t)1 << 47)) continue;
                if (((p >> 23) & 1u) != 1u || (p & 0x7FFFFFu) != 0u) continue;
                const uint32_t m24 = (uint32_t)(p >> 24);
                if (!(m24 & 1u)) continue;
                int v2 = 0;
                for (uint32_t probe = m24 + 1u; !(probe & 1u); probe >>= 1) v2++;
                if (v2 < 7) continue;
                const int k = v2 + 1, ex = 150 - k - eid + 126;
                if (ex < 1 || ex > 254) continue;
                const uint32_t xbits = ((uint32_t)ex << 23) | (mx & 0x7FFFFFu);
                if (!(fabsf(bits2f(xbits)) <= amax)) continue;  // amax must stay the row maximum
                for (int i = 0; i < K; i++) x[i] = 0.0f;
                x[0] = amax;
                x[1] = bits2f(xbits);
                x[2] = bits2f(xbits | 0x80000000u);
                compare("rne-tie", K);
                ++inserted;
                break;
            }
        }
    printf("rne_tie rows=%d\n", inserted);
    if (!inserted) { printf("FAIL no rne-tie row could be built\n"); ++failed; }
}

int main(void) {
    static const int widths[] = {128, 896, 4864};
    static const float scales[] = {1e-3f, 1.0f, 1e3f, 1e-30f, 1e30f};
    for (unsigned w = 0; w < sizeof(widths) / sizeof(widths[0]); w++) {
        const int K = widths[w];
        for (unsigned s = 0; s < sizeof(scales) / sizeof(scales[0]); s++)
            for (int rep = 0; rep < 8; rep++) {
                for (int i = 0; i < K; i++) x[i] = ((float)(int)(next_random() % 2001) - 1000.0f) * scales[s];
                compare("random", K);
            }
        // Exact ties: amax = 32767 * 2^m makes id = 2^-m exactly, so x*id lands on n + 0.5.
        for (int m = 0; m < 6; m++) {
            const float unit = (float)(1 << m);
            for (int i = 0; i < K; i++)
                x[i] = ((float)(int)(next_random() % 4001) - 2000.0f + 0.5f) * unit;
            x[0] = 32767.0f * unit;
            compare("tie", K);
        }
        // Random finite bit patterns with normal exponents only.
        for (int rep = 0; rep < 8; rep++) {
            for (int i = 0; i < K; i++) {
                uint32_t b = next_random();
                if (((b >> 23) & 0xFF) == 0 || ((b >> 23) & 0xFF) == 0xFF) b = (b & 0x807FFFFFu) | 0x3F800000u;
                x[i] = bits2f(b);
            }
            compare("bits", K);
        }
        for (int i = 0; i < K; i++)
            x[i] = (i % 3) ? ((float)(int)(next_random() % 2001) - 1000.0f) * 0.25f : 0.0f;
        compare("zeros", K);
        // Subnormal lanes: the exact variant falls back for the whole row, and the result may be non-zero.
        for (int i = 0; i < K; i++) x[i] = bits2f(1u + (next_random() % 0x7FFFFFu));
        x[0] = 1.0f;
        compare("subnormal-large-amax", K);
        for (int i = 0; i < K; i++) x[i] = bits2f(1u + (next_random() % 0x7FFFFFu));
        x[0] = 1e-34f;
        compare("subnormal-small-amax", K);
        memset(x, 0, sizeof(x));
        compare("all-zero", K);
        rne_tie_rows(K);
    }
    printf("quant_exact cases=%d failed=%d\n", cases, failed);
    return failed != 0;
}
