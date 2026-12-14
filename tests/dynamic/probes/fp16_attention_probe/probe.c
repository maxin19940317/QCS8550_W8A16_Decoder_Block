// HMX FP16 attention feasibility probe. This is an isolated experiment and is not linked into the block.
#include <HAP_perf.h>
#include <hexkl_micro.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { TILE = 32, ELEMS = TILE * TILE, TILE_BYTES = ELEMS * 2, MAX_INNER_TILES = 16 };
enum { ACT_FLAT_AT = 0, ACT_HMX_AT = 2048, WEIGHT_AT = ACT_HMX_AT + MAX_INNER_TILES * TILE_BYTES,
       ACC_HMX_AT = WEIGHT_AT + MAX_INNER_TILES * TILE_BYTES, ACC_FLAT_AT = ACC_HMX_AT + TILE_BYTES,
       CONFIG_AT = ACC_FLAT_AT + TILE_BYTES };
enum { PACK, LAYOUT, MATMUL, READBACK, COMPLETE, UNPACK, TOTAL, STAGES };
#ifndef FP16_ATTN_PROBE_REPS
#define FP16_ATTN_PROBE_REPS 5
#endif
enum { REPS = FP16_ATTN_PROBE_REPS, QK_TILES = 3808, AV_TILES = 7616, AV_GROUPS = 896 };

static uint8_t *vtcm;
static FILE *report;
static uint32_t rng_state = 0x7f4a7c15u;
static volatile uint16_t completion_sink;

#define SAY(...) do { fprintf(report, __VA_ARGS__); fflush(report); } while (0)

static uint32_t random_u32(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static float random_signed(float scale) {
    const int value = (int)(random_u32() & 0xffffu) - 32768;
    return scale * (float)value / 32768.0f;
}

static void *aligned_alloc_zero(size_t bytes) {
    void *p = memalign(2048, bytes);
    if (p)
        memset(p, 0, bytes);
    return p;
}

static uint64_t median(uint64_t *values) {
    for (int i = 1; i < REPS; ++i)
        for (int j = i; j && values[j] < values[j - 1]; --j) {
            const uint64_t value = values[j];
            values[j] = values[j - 1];
            values[j - 1] = value;
        }
    return values[REPS / 2];
}

static double usec(uint64_t ticks) {
    return (double)ticks / 19.2;
}

static void fill_case(const char *name, int inner_tiles, float *a, float *b) {
    if (!strcmp(name, "qk_random")) {
        for (int i = 0; i < inner_tiles * ELEMS; ++i) {
            a[i] = random_signed(0.75f);
            b[i] = random_signed(0.75f);
        }
    } else if (!strcmp(name, "qk_cancel")) {
        for (int tile = 0; tile < inner_tiles; ++tile) {
            for (int row = 0; row < TILE; ++row)
                for (int k = 0; k < TILE; ++k)
                    a[tile * ELEMS + row * TILE + k] = (k & 1 ? -1.0f : 1.0f) * (1.0f + 0.0007f * row);
            for (int k = 0; k < TILE; ++k)
                for (int col = 0; col < TILE; ++col)
                    b[tile * ELEMS + k * TILE + col] = 0.75f + 0.0003f * (float)(k + col);
        }
    } else {
        const int peaked = strstr(name, "peaked") != NULL;
        for (int row = 0; row < TILE; ++row) {
            float sum = 0.0f;
            for (int tile = 0; tile < inner_tiles; ++tile)
                for (int k = 0; k < TILE; ++k) {
                    const int position = tile * TILE + k;
                    const float probability = peaked
                        ? (position == row ? 0.9f : 0.1f / (float)(inner_tiles * TILE - 1))
                        : 0.02f + (float)(random_u32() & 0xffffu) / 65535.0f;
                    a[tile * ELEMS + row * TILE + k] = probability;
                    sum += probability;
                }
            if (!peaked)
                for (int tile = 0; tile < inner_tiles; ++tile)
                    for (int k = 0; k < TILE; ++k)
                        a[tile * ELEMS + row * TILE + k] /= sum;
        }
        for (int i = 0; i < inner_tiles * ELEMS; ++i)
            b[i] = random_signed(3.0f);
    }
}

static void reference(const float *a, const float *b, int inner_tiles, float *out) {
    for (int row = 0; row < TILE; ++row)
        for (int col = 0; col < TILE; ++col) {
            float sum = 0.0f;
            for (int tile = 0; tile < inner_tiles; ++tile)
                for (int k = 0; k < TILE; ++k)
                    sum += a[tile * ELEMS + row * TILE + k] * b[tile * ELEMS + k * TILE + col];
            out[row * TILE + col] = sum;
        }
}

static void metrics(const float *got, const float *want, double *max_abs, double *rel_l2, int *nonfinite) {
    double error2 = 0.0, want2 = 0.0, largest = 0.0;
    int bad = 0;
    for (int i = 0; i < ELEMS; ++i) {
        if (!isfinite(got[i])) {
            ++bad;
            continue;
        }
        const double error = (double)got[i] - want[i];
        const double absolute = fabs(error);
        if (absolute > largest)
            largest = absolute;
        error2 += error * error;
        want2 += (double)want[i] * want[i];
    }
    *max_abs = largest;
    *rel_l2 = sqrt(error2 / (want2 > 1.0e-30 ? want2 : 1.0e-30));
    *nonfinite = bad;
}

static int run_case(const char *name) {
    const int inner_tiles = !strncmp(name, "qk_", 3) ? 2 : (strstr(name, "long") ? MAX_INNER_TILES : 1);
    const size_t inputs = (size_t)inner_tiles * ELEMS;
    float *a = aligned_alloc_zero(inputs * sizeof(float));
    float *b = aligned_alloc_zero(inputs * sizeof(float));
    float *a_half_f32 = aligned_alloc_zero(inputs * sizeof(float));
    float *b_half_f32 = aligned_alloc_zero(inputs * sizeof(float));
    float *ref_input = aligned_alloc_zero(ELEMS * sizeof(float));
    float *ref_half = aligned_alloc_zero(ELEMS * sizeof(float));
    float *out = aligned_alloc_zero(ELEMS * sizeof(float));
    _Float16 *a_half = aligned_alloc_zero(inputs * sizeof(_Float16));
    _Float16 *b_half = aligned_alloc_zero(inputs * sizeof(_Float16));
    if (!a || !b || !a_half_f32 || !b_half_f32 || !ref_input || !ref_half || !out || !a_half || !b_half)
        return 1;

    fill_case(name, inner_tiles, a, b);
    reference(a, b, inner_tiles, ref_input);
    uint64_t samples[STAGES][REPS];
    int rc = 0;
    for (int pass = 0; !rc && pass <= REPS; ++pass) {
        uint64_t stage[STAGES] = {0};
        const uint64_t begin = HAP_perf_get_qtimer_count();
        uint64_t at = begin, now;
#define MARK(part) do { now = HAP_perf_get_qtimer_count(); stage[part] += now - at; at = now; } while (0)
        for (size_t i = 0; i < inputs; ++i) {
            a_half[i] = (_Float16)a[i];
            b_half[i] = (_Float16)b[i];
            a_half_f32[i] = (float)a_half[i];
            b_half_f32[i] = (float)b_half[i];
        }
        MARK(PACK);
        for (int tile = 0; !rc && tile < inner_tiles; ++tile) {
            rc = hexkl_micro_hmx_copy_submatrix_to_f16(vtcm, ACT_FLAT_AT, a_half + tile * ELEMS, 0, 0, TILE, TILE);
            if (!rc)
                rc = hexkl_micro_hmx_rm_to_ah_f16(vtcm, ACT_HMX_AT + tile * TILE_BYTES, ACT_FLAT_AT);
            if (!rc)
                rc = hexkl_micro_hmx_rm_to_wh_f16(vtcm, WEIGHT_AT + tile * TILE_BYTES,
                                                   b_half + tile * ELEMS, 0, 0, TILE);
        }
        MARK(LAYOUT);
        const uint64_t compute_begin = HAP_perf_get_qtimer_count();
        if (!rc) {
            hexkl_micro_hmx_acc_clear_f16();
            for (int tile = 0; !rc && tile < inner_tiles; ++tile)
                rc = hexkl_micro_hmx_mm_f16(vtcm, ACT_HMX_AT + tile * TILE_BYTES,
                                            WEIGHT_AT + tile * TILE_BYTES);
        }
        MARK(MATMUL);
        if (!rc)
            rc = hexkl_micro_hmx_acc_read_f16(vtcm, CONFIG_AT, ACC_HMX_AT);
        if (!rc)
            rc = hexkl_micro_hmx_ah_to_rm_f16(vtcm, ACC_FLAT_AT, ACC_HMX_AT);
        if (!rc)
            completion_sink = *(volatile uint16_t *)(vtcm + ACC_FLAT_AT);
        MARK(READBACK);
        stage[COMPLETE] = HAP_perf_get_qtimer_count() - compute_begin;
        if (!rc)
            rc = hexkl_micro_hmx_copy_f16_to_f32_submatrix(vtcm, ACC_FLAT_AT, out, 0, 0, TILE, TILE);
        MARK(UNPACK);
        stage[TOTAL] = HAP_perf_get_qtimer_count() - begin;
#undef MARK
        if (pass)
            for (int i = 0; i < STAGES; ++i)
                samples[i][pass - 1] = stage[i];
    }
    reference(a_half_f32, b_half_f32, inner_tiles, ref_half);
#ifdef FP16_ATTN_PROBE_MUT
    out[0] += 1.0f;
#endif
    double input_max, input_rel, acc_max, acc_rel;
    int input_nonfinite, acc_nonfinite;
    metrics(ref_half, ref_input, &input_max, &input_rel, &input_nonfinite);
    metrics(out, ref_half, &acc_max, &acc_rel, &acc_nonfinite);
    const int nonfinite = input_nonfinite + acc_nonfinite;
    uint64_t middle[STAGES];
    for (int i = 0; i < STAGES; ++i)
        middle[i] = median(samples[i]);
    SAY("CASE %s inner_tiles=%d nonfinite=%d input_max_abs=%.9g input_rel_l2=%.9g acc_max_abs=%.9g acc_rel_l2=%.9g "
        "us pack=%.3f layout=%.3f matmul=%.3f readback=%.3f complete=%.3f unpack=%.3f total=%.3f\n",
        name, inner_tiles, nonfinite, input_max, input_rel, acc_max, acc_rel, usec(middle[PACK]), usec(middle[LAYOUT]),
        usec(middle[MATMUL]), usec(middle[READBACK]), usec(middle[COMPLETE]), usec(middle[UNPACK]),
        usec(middle[TOTAL]));
    free(a); free(b); free(a_half_f32); free(b_half_f32); free(ref_input); free(ref_half); free(out);
    free(a_half); free(b_half);
    return rc || nonfinite || acc_rel > 0.02 || acc_max > 0.25;
}

int main(int argc, char **argv) {
    report = argc > 1 ? fopen(argv[1], "w") : stdout;
    if (!report)
        return 4;
    uint32_t vtcm_size = 0, fp16_rate = 0;
    if (hexkl_micro_hw_init(&vtcm, &vtcm_size, &fp16_rate) || !vtcm)
        return 2;
    const uint32_t need = CONFIG_AT + hexkl_micro_hmx_config_size();
    if (!fp16_rate || need > vtcm_size || hexkl_micro_hmx_lock())
        return 3;
    const int setup = hexkl_micro_hmx_setup_acc_read_f16(vtcm, CONFIG_AT);
    SAY("FP16_ATTN_PROBE fp16_rate=%u reps=%d qk_tiles=%d av_tiles=%d av_groups=%d\n",
        (unsigned)fp16_rate, REPS, QK_TILES, AV_TILES, AV_GROUPS);
    static const char *const names[] = {
        "qk_random", "qk_cancel", "av_random", "av_peaked", "av_long_random", "av_long_peaked"};
    int failed = 0;
    for (int i = 0; !setup && i < 6; ++i)
        failed += run_case(names[i]);
    const int unlock = hexkl_micro_hmx_unlock();
    SAY("FP16_ATTN_PROBE cases=6 failed=%d setup=%d unlock=%d\n", failed, setup, unlock);
    if (report != stdout)
        fclose(report);
    return failed || setup || unlock;
}
