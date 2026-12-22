#include "fixed_prefill_kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { COUNT = 512 * 4864 };
struct encoding_entry { double scale; int32_t offset; uint32_t reserved; };

static int read_exact(const char *dir, const char *name, void *data, size_t bytes) {
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (n <= 0 || (size_t)n >= sizeof(path)) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int bad = fread(data, 1, bytes, f) != bytes || fgetc(f) != EOF;
    return fclose(f) || bad ? -1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *report = fopen(argv[1], "w");
    if (!report) return 2;
    struct encoding_entry e[5];
    uint16_t *gate = memalign(128, (size_t)COUNT * 2);
    uint16_t *up = memalign(128, (size_t)COUNT * 2);
    uint16_t *expected = memalign(128, (size_t)COUNT * 2);
    uint16_t *actual = memalign(128, (size_t)COUNT * 2);
    uint16_t *table = memalign(128, 65536 * 2);
    int status = 1;
    if (!gate || !up || !expected || !actual || !table ||
        read_exact(argv[2], "encodings.bin", e, sizeof(e)) ||
        read_exact(argv[2], "gate.u16", gate, (size_t)COUNT * 2) ||
        read_exact(argv[2], "up.u16", up, (size_t)COUNT * 2) ||
        read_exact(argv[2], "product.u16", expected, (size_t)COUNT * 2)) goto done;
    for (int i = 0; i < 5; ++i) if (e[i].reserved) goto done;
    struct fixed_encoding enc[5];
    for (int i = 0; i < 5; ++i) enc[i] = (struct fixed_encoding){e[i].scale, e[i].offset};
    if (fixed_prefill_silu_table(enc[0], enc[1], enc[2], table, 65536)) goto done;
    fixed_prefill_swiglu_stats_reset();
    if (fixed_prefill_swiglu_hvx(gate, up, COUNT, table, enc[2], enc[3], enc[4], actual)) goto done;
    size_t mismatch = 0, first = COUNT;
    for (size_t i = 0; i < COUNT; ++i)
        if (actual[i] != expected[i]) { if (!mismatch) first = i; ++mismatch; }
    uint64_t fast, fallback;
    fixed_prefill_swiglu_stats(&fast, &fallback);
    if (fprintf(report, "codes=%u mismatch=%zu first=%zu fast=%llu fallback=%llu\n", COUNT, mismatch, first,
                (unsigned long long)fast, (unsigned long long)fallback) < 0 ||
        mismatch || !fast || fast + fallback != COUNT) goto done;
    status = 0;
done:
    free(table); free(actual); free(expected); free(up); free(gate);
    return fclose(report) ? 1 : status;
}
