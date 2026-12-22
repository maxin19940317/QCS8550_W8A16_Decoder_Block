#include "fixed_prefill_softmax.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint16_t table[65536];
static uint32_t seed = 0xc625a3f1u;

static int check(size_t n, size_t entries, int peak, int alias) {
    uint16_t scores[512], output[512], weights[512];
    uint16_t top = 0;
    for (size_t i = 0; i < n; ++i) {
        seed = seed * 1664525u + 1013904223u;
        scores[i] = peak ? (i == n / 2 ? UINT16_MAX : 0) : (uint16_t)(seed >> 25);
        if (scores[i] > top) top = scores[i];
    }
    uint32_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        const size_t delta = top - scores[i];
        weights[i] = delta < entries ? table[delta] : 0;
        sum += weights[i];
    }
    uint16_t *dest = alias ? scores : output;
    if (fixed_prefill_softmax(scores, n, table, entries, 0, dest)) return 1;
    for (size_t i = 0; i < n; ++i) {
        const unsigned q = ((uint32_t)weights[i] << 16) / sum;
        if (dest[i] != (q > UINT16_MAX ? UINT16_MAX : q)) return 1;
    }
    return 0;
}

int main(void) {
    static const double scales[] = {0.002315133111551404, 100.0, 1e-10};
    static const size_t lengths[] = {1, 31, 63, 64, 65, 127, 511, 512};
    int failures = 0, cases = 0;
    for (size_t i = 0; i < sizeof(scales) / sizeof(scales[0]); ++i) {
        const size_t entries = fixed_prefill_exp_table(scales[i], table, sizeof(table) / sizeof(table[0]));
        if (!entries) return 1;
#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_DIRECT_LOOKUP
        if (entries != 65536) return 1;
        size_t first_zero = 0;
        while (first_zero < entries && table[first_zero]) ++first_zero;
        for (size_t j = first_zero; j < entries; ++j)
            if (table[j]) return 1;
#endif
        for (size_t j = 0; j < sizeof(lengths) / sizeof(lengths[0]); ++j)
            for (int peak = 0; peak <= 1; ++peak)
                for (int alias = 0; alias <= 1; ++alias, ++cases)
                    failures += check(lengths[j], entries, peak, alias);
    }
    if (fixed_prefill_exp_table(0, table, 65536) || fixed_prefill_exp_table(-1, table, 65536) ||
        fixed_prefill_exp_table(0.01, table, 1)) return 1;
    uint16_t out = 42, score = 0;
    if (!fixed_prefill_softmax(&score, 0, table, 1, 0, &out) || out != 42) return 1;
    printf("fixed prefill softmax: cases=%d failed=%d\n", cases, failures);
    return failures != 0;
}
