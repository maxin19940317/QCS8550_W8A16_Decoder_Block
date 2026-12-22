#include "../../../src/fixed/dsp/fixed_prefill.c"
#include <stdio.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "cold-path line=%d: %s\n", __LINE__, #c); return 1; } } while (0)
static uint16_t x[HIDDEN] __attribute__((aligned(128)));
static uint16_t y[HIDDEN] __attribute__((aligned(128)));
static double gamma[HIDDEN], bias[HIDDEN];
static uint32_t seed = UINT32_C(0xb7192043);

int main(int argc, char **argv) {
    CHECK(argc == 1 || argc == 2);
#ifndef __HVX__
    puts("RMS_COLD_PATH NOT_RUN target HVX required");
    return 2;
#else
    for (size_t i = 0; i < HIDDEN; ++i) { x[i] = (uint16_t)(100 + i); gamma[i] = 1; bias[i] = 0; }
    const struct fixed_prefill_rms_work work = {.gamma = gamma, .bias = bias, .in = {1, 0}, .out = {1, 0}};
    unsigned cases = 0;
    for (unsigned test = 0; test < 2084; ++test) {
        uint32_t failed;
        if (test < 32) failed = UINT32_C(1) << test;
        else if (test == 32) failed = 0;
        else if (test == 33) failed = UINT32_MAX;
        else if (test == 34) failed = UINT32_C(0xaaaaaaaa);
        else if (test == 35) failed = UINT32_C(0x55555555);
        else { seed = seed * UINT32_C(1664525) + UINT32_C(1013904223); failed = seed; }
        int32_t flags[32] __attribute__((aligned(128)));
        for (unsigned lane = 0; lane < 32; ++lane) flags[lane] = !(failed & (UINT32_C(1) << lane));
#ifdef DECODER_BLOCK_FIXED_T512_RMS_SPLIT_FALLBACK
        HVX_Vector flag_vector;
        memcpy(&flag_vector, flags, sizeof flag_vector);
        const HVX_VectorPred safe = Q6_Q_vcmp_eq_VwVw(flag_vector, Q6_V_vsplat_R(1));
        const uint32_t actual_mask = rms_failed_half(safe);
        const HVX_VectorPred safe_sf = Q6_Q_vcmp_gt_VsfVsf(Q6_Vsf_equals_Vw(flag_vector), Q6_V_vzero());
        CHECK(rms_failed_half(safe_sf) == actual_mask);
#ifdef DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK
        CHECK(actual_mask == failed);
#else
        CHECK(actual_mask == (failed ? UINT32_MAX : 0));
#endif
#endif
        for (size_t base = 0; base <= 32; base += 32) {
            memset(y, 0xa5, sizeof y);
#ifdef DECODER_BLOCK_FIXED_T512_RMS_MASK_FALLBACK
            rms_fallback_32(&work, x, base, 1.0, failed, y);
#else
            rms_fallback_32(&work, x, base, 1.0, flags, y);
#endif
            for (size_t i = 0; i < HIDDEN; ++i) {
                const int selected = i >= base && i < base + 32 && (failed & (UINT32_C(1) << (i-base)));
                CHECK(y[i] == (selected ? x[i] : UINT16_C(0xa5a5)));
            }
            ++cases;
        }
    }
    printf("RMS_COLD_PATH PASS cases=%u zero_mask=1 high_bit=1 hvx=1\n", cases);
    if (argc == 2) {
        FILE *f = fopen(argv[1], "wb"); CHECK(f);
        const int n = fprintf(f, "RMS_COLD_PATH PASS cases=%u zero_mask=1 high_bit=1 hvx=1\n", cases);
        CHECK(n > 0 && !fclose(f));
    }
    return 0;
#endif
}
