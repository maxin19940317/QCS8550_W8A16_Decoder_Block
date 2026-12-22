#include "fixed_prefill_kernels.h"

#include <stdio.h>
#include <stdlib.h>

enum { ROWS = 512, DIM = 64, Q_HEADS = 14, K_HEADS = 2,
       Q_COUNT = ROWS * Q_HEADS * DIM, K_COUNT = ROWS * K_HEADS * DIM };

static int read_exact(const char *dir, const char *name, void *data, size_t bytes) {
    char path[1024];
    const int n = snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (n <= 0 || (size_t)n >= sizeof(path)) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    const int bad = fread(data, 1, bytes, f) != bytes || fgetc(f) != EOF;
    return fclose(f) || bad ? -1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *report = fopen(argv[1], "w");
    if (!report) return 2;
    uint16_t *q = malloc(Q_COUNT * sizeof *q), *q_expected = malloc(Q_COUNT * sizeof *q_expected);
    uint16_t *q_actual = malloc(Q_COUNT * sizeof *q_actual);
    uint16_t *k = malloc(K_COUNT * sizeof *k), *k_expected = malloc(K_COUNT * sizeof *k_expected);
    uint16_t *k_actual = malloc(K_COUNT * sizeof *k_actual);
    uint16_t *cos_codes = malloc(ROWS * DIM * sizeof *cos_codes);
    uint16_t *sin_codes = malloc(ROWS * DIM * sizeof *sin_codes);
    uint16_t *map = malloc(2u * 65536u * sizeof *map);
    float sign[DIM];
    int status = 1;
    const struct fixed_rope_encodings qe = {
        {0.0006013261736370623, -23270}, {0.0006013261736370623, -23270},
        {0.0005836478085257113, -43545}, {3.051804378628731e-05, -32768},
        {3.051804378628731e-05, -32768}, {0.000730797415599227, -30758},
        {0.0006879661232233047, -33158}, {0.0007360749295912683, -31007},
        FIXED_ROPE_HEAD_MAJOR};
    const struct fixed_rope_encodings ke = {
        {0.00035004038363695145, -31262}, {0.00035004038363695145, -31262},
        {0.0003500350285321474, -34273}, {3.051804378628731e-05, -32768},
        {3.051804378628731e-05, -32768}, {0.0003500239981804043, -31262},
        {0.00017254742851946503, -31291}, {0.0004804637865163386, -30388},
        FIXED_ROPE_ROW_MAJOR};
    if (!q || !q_expected || !q_actual || !k || !k_expected || !k_actual ||
        !cos_codes || !sin_codes || !map ||
        read_exact(argv[2], "q.u16", q, Q_COUNT * sizeof *q) ||
        read_exact(argv[2], "q_rope.u16", q_expected, Q_COUNT * sizeof *q_expected) ||
        read_exact(argv[2], "k.u16", k, K_COUNT * sizeof *k) ||
        read_exact(argv[2], "k_out.u16", k_expected, K_COUNT * sizeof *k_expected) ||
        read_exact(argv[2], "cos.u16", cos_codes, ROWS * DIM * sizeof *cos_codes) ||
        read_exact(argv[2], "sin.u16", sin_codes, ROWS * DIM * sizeof *sin_codes) ||
        read_exact(argv[2], "rope_sign.f32", sign, sizeof sign)) goto done;
    fixed_prefill_rope_stats_reset();
    if (fixed_prefill_rope_map(qe.input, qe.swap, qe.signed_value, map) ||
        fixed_prefill_rope_rows_mapped(q, ROWS, Q_HEADS, cos_codes, sin_codes, sign, &qe, map, q_actual) ||
        fixed_prefill_rope_map(ke.input, ke.swap, ke.signed_value, map) ||
        fixed_prefill_rope_rows_mapped(k, ROWS, K_HEADS, cos_codes, sin_codes, sign, &ke, map, k_actual)) goto done;
    size_t q_diff = 0, k_diff = 0;
    for (size_t i = 0; i < Q_COUNT; ++i) q_diff += q_actual[i] != q_expected[i];
    for (size_t i = 0; i < K_COUNT; ++i) k_diff += k_actual[i] != k_expected[i];
    uint64_t cf, cb, sf, sb;
    fixed_prefill_rope_stats(&cf, &cb, &sf, &sb);
    if (fprintf(report, "q_codes=%u q_diff=%zu k_codes=%u k_diff=%zu cos_fast=%llu cos_fallback=%llu sin_fast=%llu sin_fallback=%llu\n",
                Q_COUNT, q_diff, K_COUNT, k_diff, (unsigned long long)cf, (unsigned long long)cb,
                (unsigned long long)sf, (unsigned long long)sb) < 0 ||
        q_diff || k_diff || cf + cb != Q_COUNT + K_COUNT || sf + sb != Q_COUNT + K_COUNT) goto done;
    status = 0;
done:
    free(map); free(sin_codes); free(cos_codes); free(k_actual); free(k_expected); free(k);
    free(q_actual); free(q_expected); free(q);
    return fclose(report) ? 1 : status;
}
