// Host driver of the fixed-route C block, for checking it before any device run.
// usage: fixed_host WEIGHTS PROFILE HIDDEN.f32 FIRST STEPS PREFIX_K|- PREFIX_V|- OUT_DIR
// HIDDEN holds one row per step, indexed by the absolute position minus the position of its first row.
#include "decoder_block.h"
#include "fixed/fixed_block.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *load(const char *path, size_t *bytes) {
    FILE *f = fopen(path, "rb");
    if (!f || fseek(f, 0, SEEK_END)) exit(2);
    const long size = ftell(f);
    void *data = size > 0 ? malloc((size_t)size) : NULL;
    if (!data || fseek(f, 0, SEEK_SET) || fread(data, 1, (size_t)size, f) != (size_t)size) exit(2);
    fclose(f);
    *bytes = (size_t)size;
    return data;
}

static void save(const char *directory, const char *name, const void *data, size_t bytes) {
    char path[4096];
    if (snprintf(path, sizeof path, "%s/%s", directory, name) >= (int)sizeof path) exit(2);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(data, 1, bytes, f) != bytes || fclose(f)) exit(2);
}

int main(int argc, char **argv) {
    if (argc != 9) return 2;
    size_t weight_bytes, profile_bytes, hidden_bytes, k_bytes = 0, v_bytes = 0;
    void *weights = load(argv[1], &weight_bytes), *profile = load(argv[2], &profile_bytes);
    const float *hidden = load(argv[3], &hidden_bytes);
    const unsigned first = (unsigned)strtoul(argv[4], NULL, 10), steps = (unsigned)strtoul(argv[5], NULL, 10);
    struct fixed_block *block;
    if (!steps || hidden_bytes != (size_t)steps * DECODER_BLOCK_HIDDEN * sizeof *hidden ||
        fixed_block_create(weights, weight_bytes, profile, profile_bytes, &block))
        return 3;
    if (strcmp(argv[6], "-")) {
        const uint16_t *k = load(argv[6], &k_bytes), *v = load(argv[7], &v_bytes);
        const size_t expected = (size_t)first * DECODER_BLOCK_KV * sizeof *k;
        if (k_bytes != expected || v_bytes != expected || fixed_block_write_kv(block, first, k, v)) return 4;
    }
    uint16_t *output = malloc((size_t)steps * DECODER_BLOCK_HIDDEN * sizeof *output);
    if (!output) return 2;
    for (unsigned i = 0; i < steps; ++i)
        if (fixed_block_run(block, first + i, hidden + (size_t)i * DECODER_BLOCK_HIDDEN,
                            output + (size_t)i * DECODER_BLOCK_HIDDEN))
            return 5;
    const size_t kv = (size_t)fixed_block_length(block) * DECODER_BLOCK_KV;
    uint16_t *k = malloc(kv * sizeof *k), *v = malloc(kv * sizeof *v);
    if (!k || !v) return 2;
    fixed_block_read_kv(block, k, v);
    save(argv[8], "hidden_out.u16", output, (size_t)steps * DECODER_BLOCK_HIDDEN * sizeof *output);
    save(argv[8], "k.u16", k, kv * sizeof *k);
    save(argv[8], "v.u16", v, kv * sizeof *v);
    fixed_block_destroy(block);
    return 0;
}
