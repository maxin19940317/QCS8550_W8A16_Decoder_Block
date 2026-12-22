#include <hexkl_micro.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fixed_profile.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
static uint64_t weights_count[2], activation_count[2], readback_count[2];
static unsigned mm_count, clear_count, read_count;
static int fail_mm = -1, fail_read = -1;
static int counted_mm(uint8_t *v, uint32_t a, uint32_t w) {
    if ((int)mm_count++ == fail_mm) return -1;
    return hexkl_micro_hmx_mm_u8i8(v, a, w);
}
static int counted_read(uint8_t *v, uint32_t c, uint32_t r) {
    if ((int)read_count++ == fail_read) return -1;
    return hexkl_micro_hmx_acc_read_int32(v, c, r);
}
static void counted_clear(void) {
    ++clear_count;
    hexkl_micro_hmx_acc_clear_int32();
}
#undef FIXED_MEMORY_ADD
#define FIXED_MEMORY_ADD(field, index, bytes) (field##_count[index] += (bytes))
#define hexkl_micro_hmx_mm_u8i8 counted_mm
#define hexkl_micro_hmx_acc_read_int32 counted_read
#define hexkl_micro_hmx_acc_clear_int32 counted_clear
/* Exercise the real backend and private panel transaction state, not HMX_FAKE. */
#include "../../../src/fixed/dsp/fixed_prefill_hmx.c"

static void *zero(size_t size) {
    void *p = NULL;
    CHECK(posix_memalign(&p, 2048, size) == 0);
    memset(p, 0, size);
    return p;
}
static void reset_counts(void) {
    memset(weights_count, 0, sizeof weights_count);
    memset(activation_count, 0, sizeof activation_count);
    memset(readback_count, 0, sizeof readback_count);
    mm_count = read_count = clear_count = 0;
}
static struct fixed_av_panel panel;
static int call_av(struct fixed_prefill_hmx *h, const uint16_t *p, size_t first,
                   const uint8_t *v, struct fixed_encoding pe, struct fixed_encoding ve,
                   struct fixed_encoding out, uint16_t *actual) {
    if (h->panel_active) return fixed_prefill_hmx_av_panel(h, &panel, v, pe, ve, out, actual);
    return fixed_prefill_hmx_av(h, p, 64, first, v, pe, ve, out, actual);
}
int main(void) {
    int widths[7], outputs[7];
    int8_t *w = zero(128 * 32);
    const int8_t *weights[7];
    for (int i = 0; i < 7; ++i) { widths[i] = 128; outputs[i] = 32; weights[i] = w; }
    struct fixed_prefill_hmx *h = NULL;
    CHECK(!fixed_prefill_hmx_create(weights, widths, outputs, 7, &h));
    CHECK(!fixed_prefill_hmx_lock(h));
    CHECK(RESULT_AT - WEIGHT_AT == 155648);
    CHECK(h->vtcm_plan.bytes >= CONFIG_AT + hexkl_micro_hmx_config_size());
    uint16_t *p = zero(14 * 64 * 512 * sizeof(*p));
    uint8_t *v = zero(512 * 128);
    uint16_t *actual = zero(64 * 896 * sizeof(*actual));
    uint16_t *expected = zero(64 * 896 * sizeof(*expected));
    panel.bytes = zero(14 * 2 * 64 * 512);
    panel.sums = zero(14 * 64 * sizeof(*panel.sums));
    struct fixed_encoding pe = {1.0 / 65536.0, 0}, ve = {0.125, -128}, out = {0.125, -30000};
    uint64_t total_weights = 0;
    for (int panels = 0; panels < 2; ++panels) {
        h->panel_active = panels;
        h->av_next = 0;
        memset(h->value_panels, 0xa5, 2 * 512 * 64);
        for (size_t first = 0; first < 512; first += 64) {
            const size_t width = first + 64;
            panel.first = first;
            memset(panel.bytes, 0, 14 * 2 * 64 * width);
            h->qk_next = width; /* QK production is outside this AV-only test. */
            for (size_t i = 0; i < 512 * 128; ++i)
                if (!panels || i / 128 >= first) v[i] = (uint8_t)(i * 37 + first + panels);
            memset(p, 0, 14 * 64 * 512 * sizeof(*p));
            for (size_t head = 0; head < 14; ++head)
                for (size_t row = 0; row < 64; ++row) {
                    size_t col = first + row;
                    uint16_t code = (uint16_t)(65535 - head * 257 - row);
                    p[(head * 64 + row) * 512 + col] = code;
                    size_t at = 2 * head * 64 * width + (col / 32 * 64 + row) * 32 + col % 32;
                    panel.bytes[at] = (uint8_t)code;
                    panel.bytes[at + 64 * width] = (uint8_t)(code >> 8);
                    panel.sums[head * 64 + row] = code;
                    /* Deliberately poison the causal tail; backend must ignore it. */
                    for (size_t k = col + 1; k < 512; ++k) p[(head * 64 + row) * 512 + k] = 65535;
                    for (size_t d = 0; d < 64; ++d) {
                        int64_t product = (int64_t)code * ((int)v[col * 128 + (head / 7) * 64 + d] - 128);
                        double block = floor((double)product / 256.0);
                        expected[row * 896 + head * 64 + d] = (uint16_t)floor(block / 256.0 + 30000.5);
                    }
                }
            /* Fail after partial work in both groups, then retry the same tile. */
            if (first == 0 || first == 448) {
                for (int fault = 0; fault < 3; ++fault) {
                    reset_counts();
                    fail_mm = fault == 0 ? 3 : -1;
                    fail_read = fault == 1 ? 31 : -1;
                    fixed_prefill_av_fault_inject(fault == 2 ? 1 : -1, 13, 1);
                    memset(actual, 0x5a, 64 * 896 * sizeof(*actual));
                    CHECK(call_av(h, p, first, v, pe, ve, out, actual) != 0);
                    for (size_t j = 0; j < 64 * 896; ++j) CHECK(actual[j] == 0x5a5a);
                    if (panels) CHECK(h->av_next == first);
                }
                fail_mm = fail_read = -1;
                fixed_prefill_av_fault_inject(-1, -1, -1);
            }
            reset_counts();
            memset(h->vtcm + WEIGHT_AT + 32768, 0xa5, RESULT_AT - WEIGHT_AT - 32768);
            CHECK(!call_av(h, p, first, v, pe, ve, out, actual));
            for (size_t j = WEIGHT_AT + 32768; j < RESULT_AT; ++j) CHECK(h->vtcm[j] == 0xa5);
            CHECK(!memcmp(actual, expected, 64 * 896 * sizeof(*actual)));
            CHECK(mm_count == 14 * 2 * 2 * width / 32);
            CHECK(clear_count == 56 && read_count == 56);
#ifdef DECODER_BLOCK_FIXED_T512_AV_GQA_RESIDENT
            CHECK(weights_count[1] == 2 * width * 64);
#else
            CHECK(weights_count[1] == 14 * width * 64);
#endif
            CHECK(activation_count[1] == 14 * 2 * 64 * width);
            CHECK(readback_count[1] == 56 * 8192);
            if (!panels) total_weights += weights_count[1];
            if (panels) CHECK(h->av_next == width);
            printf("AV first=%zu panels=%d PASS weights=%llu mm=%u\n", first, panels,
                   (unsigned long long)weights_count[1], mm_count);
        }
    }
    printf("AV total_weights=%llu\n", (unsigned long long)total_weights);
    fixed_prefill_hmx_unlock(h);
    fixed_prefill_hmx_destroy(h);
    free(panel.sums); free(panel.bytes);
    free(expected); free(actual); free(v); free(p); free(w);
    puts("R7_AV_RESIDENCY PASS");
    return 0;
}
