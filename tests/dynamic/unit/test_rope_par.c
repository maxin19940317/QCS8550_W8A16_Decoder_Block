// hexagon-sim test: the part-split bias, RoPE and K/V finiteness job must reproduce the serial loop of
// block_rows bit for bit for every part count, and report a non-finite K or V row.
#include "prefill_prepare.h"
#include <stdio.h>
#include <string.h>

enum { ROWS = 64, H = DECODER_BLOCK_HIDDEN, V = DECODER_BLOCK_KV, D = DECODER_BLOCK_HEAD };
static float query[2][ROWS * H], key[2][ROWS * V], value[2][ROWS * V];
static float bq[H], bk[V], bv[V], table[(ROWS + 3) * D];
static uint32_t state = 0x1234ABCDu;

static uint32_t next_random(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}
static float random_float(void) {
    return ((float)(int32_t)next_random() / 2147483648.0f) * (1.0f + (float)(next_random() & 15u));
}
static void fill(float *x, int n) {
    for (int i = 0; i < n; ++i) x[i] = random_float();
}

// The serial reference is the loop of block_rows, written out independently of the job code.
static int serial(float *q, float *k, float *v, int rows) {
    for (int i = 0; i < rows; ++i) {
        float *qi = q + i * H, *ki = k + i * V, *vi = v + i * V;
        for (int n = 0; n < H; ++n) qi[n] += bq[n];
        for (int n = 0; n < V; ++n) {
            ki[n] += bk[n];
            vi[n] += bv[n];
        }
        const float *t = table + i * D;
        for (int h = 0; h < H; h += D)
            for (int j = 0; j < D / 2; ++j) {
                const float x = qi[h + j], y = qi[h + j + D / 2];
                qi[h + j] = x * t[j] - y * t[j + D / 2];
                qi[h + j + D / 2] = x * t[j + D / 2] + y * t[j];
            }
        for (int h = 0; h < V; h += D)
            for (int j = 0; j < D / 2; ++j) {
                const float x = ki[h + j], y = ki[h + j + D / 2];
                ki[h + j] = x * t[j] - y * t[j + D / 2];
                ki[h + j + D / 2] = x * t[j + D / 2] + y * t[j];
            }
        for (int n = 0; n < V; ++n)
            if (!isfinite(ki[n]) || !isfinite(vi[n])) return DECODER_BLOCK_BLOCK_NUMERIC;
    }
    return DECODER_BLOCK_OK;
}

static int split(float *q, float *k, float *v, int rows, int parts) {
    int status[4] = {0};
    const struct decoder_block_rope_job job = {
        .rows = rows, .query = q, .key = k, .value = v, .bq = bq, .bk = bk, .bv = bv, .table = table,
        .status = status,
    };
    for (int part = 0; part < parts; ++part) decoder_block_rope_part(&job, part, parts);
    for (int part = 0; part < parts; ++part)
        if (status[part]) return status[part];
    return DECODER_BLOCK_OK;
}

int main(void) {
    int failed = 0, cases = 0;
    for (int round = 0; round < 6; ++round)
        for (int rows = 1; rows <= ROWS; rows += (rows < 8 ? 1 : 19))
            for (int parts = 1; parts <= 4; ++parts) {
                fill(query[0], rows * H);
                fill(key[0], rows * V);
                fill(value[0], rows * V);
                fill(bq, H);
                fill(bk, V);
                fill(bv, V);
                fill(table, (ROWS + 3) * D);
                memcpy(query[1], query[0], sizeof(query[0]));
                memcpy(key[1], key[0], sizeof(key[0]));
                memcpy(value[1], value[0], sizeof(value[0]));
                const int want = serial(query[0], key[0], value[0], rows);
                const int got = split(query[1], key[1], value[1], rows, parts);
                ++cases;
                if (want != got || memcmp(query[0], query[1], rows * H * sizeof(float)) ||
                    memcmp(key[0], key[1], rows * V * sizeof(float)) ||
                    memcmp(value[0], value[1], rows * V * sizeof(float))) {
                    ++failed;
                    printf("FAIL rows=%d parts=%d want=%d got=%d\n", rows, parts, want, got);
                }
            }
    // A non-finite K or V element in any row must be reported whatever the split.
    for (int parts = 1; parts <= 4; ++parts)
        for (int poison = 0; poison < 4; ++poison) {
            fill(query[1], 5 * H);
            fill(key[1], 5 * V);
            fill(value[1], 5 * V);
            fill(bq, H);
            fill(bk, V);
            fill(bv, V);
            fill(table, 8 * D);
            float *target = (poison & 1) ? value[1] : key[1];
            target[(poison / 2 ? 4 : 1) * V + 7] = (poison & 1) ? __builtin_inff() : __builtin_nanf("");
            ++cases;
            if (split(query[1], key[1], value[1], 5, parts) != DECODER_BLOCK_BLOCK_NUMERIC) {
                ++failed;
                printf("FAIL poison=%d parts=%d accepted\n", poison, parts);
            }
        }
    printf("rope_par cases=%d failed=%d\n", cases, failed);
    return failed != 0;
}
