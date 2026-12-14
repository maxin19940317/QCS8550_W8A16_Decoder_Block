// Exercise the actual HMX AV implementation with adversarial, deterministic panels.
#include "../../../src/dynamic/dsp/linear_hmx.c"
#include <float.h>
#include <stdio.h>

static float values[512][DECODER_BLOCK_KV] __attribute__((aligned(128)));
static float output[64][DECODER_BLOCK_HIDDEN] __attribute__((aligned(128)));
static FILE *report;

static int check_value_bounds(struct decoder_hmx *h) {
    const int16_t *codes;
    const float *scales;
    memset(values, 0, sizeof(values));
    values[0][0] = FLT_MAX;
    values[1][0] = -FLT_MAX;
    values[0][64] = 32767.0f;
    values[1][64] = -32767.0f;
    if (decoder_hmx_av16_values(h, values[0], 0, &codes, &scales) ||
        !isfinite(scales[0]) || scales[0] <= 0 ||
        codes[0] != 32767 || codes[DECODER_BLOCK_KV] != -32767 ||
        scales[64] != 1.0f || codes[64] != 32767 ||
        codes[DECODER_BLOCK_KV + 64] != -32767 ||
        scales[1] != 0.0f || codes[1] != 0)
        return 1;
    values[3][2] = NAN;
    if (decoder_hmx_av16_values(h, values[0], 0, &codes, &scales) != DECODER_BLOCK_BLOCK_NUMERIC)
        return 1;
    values[3][2] = INFINITY;
    return decoder_hmx_av16_values(h, values[0], 0, &codes, &scales) != DECODER_BLOCK_BLOCK_NUMERIC;
}

static int run_case(struct decoder_hmx *h, unsigned first) {
    struct decoder_qk16 *s = h->qk;
    for (unsigned p = 0; p < first + ROWS; ++p)
        for (int d = 0; d < DECODER_BLOCK_KV; ++d) {
            const int v = (int)((p * 19 + d * 13) % 31) - 15;
            values[p][d] = d % 11 == 0 ? 0.0f :
                           (float)v * (d < 64 ? 0.03125f : 0.5f) * (1 + d % 5);
        }
    const int16_t *codes;
    const float *scales;
    for (unsigned p = 0; p <= first; p += ROWS)
        if (decoder_hmx_av16_values(h, values[0], p, &codes, &scales)) return 1;
    for (unsigned panel = 0; panel < (first + ROWS) / TILE; ++panel)
        for (int d = 0; d < DECODER_BLOCK_KV; ++d) {
            float peak = 0;
            for (int p = 0; p < TILE; ++p)
                peak = fmaxf(peak, fabsf(values[panel * TILE + p][d]));
            if (scales[panel * DECODER_BLOCK_KV + d] != peak / 32767.0f) return 1;
            for (int p = 0; p < TILE; ++p) {
                const int16_t code = codes[(panel * TILE + p) * DECODER_BLOCK_KV + d];
                if (!peak && code) return 1;
                if (peak && fabsf(code * scales[panel * DECODER_BLOCK_KV + d] -
                                   values[panel * TILE + p][d]) > scales[panel * DECODER_BLOCK_KV + d])
                    return 1;
            }
        }
    for (int head = 0; head < QK_HEADS; ++head)
        for (unsigned row = 0; row < ROWS; ++row) {
            s->sums[head][row] = 1.0f;
            for (unsigned p = 0; p < first + row + 1; ++p) {
                static const uint16_t patterns[] = {0, 1, 255, 256, 32767, 32768, 65534, 65535};
                const uint16_t q = patterns[(p + row + head) % 8];
                s->p16[head][row][p] = q;
                s->score[head][row][p] = (float)q / 65535.0f;
            }
        }
    if (decoder_hmx_av16(h, first, values[0], output[0])) return 1;
    for (int head = 0; head < QK_HEADS; ++head)
        for (unsigned row = 0; row < ROWS; ++row) {
            const unsigned n = first + row + 1, complete = n / TILE * TILE;
            const int group = head / (QK_HEADS / QK_GROUPS);
            for (int d = 0; d < QK_HEAD; ++d) {
                const int channel = group * QK_HEAD + d;
                float want = 0.0f, magnitude = 0.0f;
                for (unsigned panel = 0; panel < complete; panel += TILE) {
                    int64_t dot = 0;
                    for (int p = 0; p < TILE; ++p)
                        dot += (int64_t)s->p16[head][row][panel + p] *
                               codes[(panel + p) * DECODER_BLOCK_KV + channel];
                    const float term = (float)dot * (scales[panel / TILE * DECODER_BLOCK_KV + channel] / 65535.0f);
                    want += term;
                    magnitude += fabsf(term);
                }
                for (unsigned p = complete; p < n; ++p) {
                    const float term = s->score[head][row][p] * values[p][channel];
                    want += term;
                    magnitude += fabsf(term);
                }
                const float got = output[row][head * QK_HEAD + d];
                if (!isfinite(got) || fabsf(got - want) > 2e-5f * (1.0f + magnitude)) {
                    fprintf(report, "FAIL first=%u row=%u head=%d d=%d got=%g want=%g\n",
                            first, row, head, d, got, want);
                    return 1;
                }
            }
        }
    return 0;
}

__attribute__((visibility("default"))) int main(int argc, char **argv) {
    report = argc > 1 ? fopen(argv[1], "w") : stdout;
    if (!report) return 1;
    uint8_t *vtcm = NULL;
    uint32_t available = 0, rate = 0;
    struct decoder_hmx h = {0};
    h.qk = memalign(2048, sizeof(*h.qk));
    if (!h.qk) return 1;
    memset(h.qk, 0, sizeof(*h.qk));
    int rc = hexkl_micro_hw_init(&vtcm, &available, &rate);
    if (rc || !vtcm || available < CONFIG_AT + hexkl_micro_hmx_config_size() || hexkl_micro_hmx_lock()) {
        free(h.qk);
        fprintf(report, "AV16_HMX setup failed\n");
        return 1;
    }
    h.vtcm = vtcm;
    rc = hexkl_micro_hmx_setup_acc_read_int32(vtcm, CONFIG_AT);
    int failed = rc != 0;
    if (!failed) failed += run_case(&h, 0);
    if (!failed) failed += run_case(&h, 64);
    if (!failed) failed += run_case(&h, 448);
    if (!failed) failed += check_value_bounds(&h);
    const int unlock = hexkl_micro_hmx_unlock();
    free(h.qk);
    fprintf(report, "AV16_HMX cases=4 failed=%d unlock=%d\n", failed, unlock);
    if (report != stdout && fclose(report)) failed = 1;
    return failed || unlock;
}
