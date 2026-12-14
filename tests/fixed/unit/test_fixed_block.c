// The C route commits output, KV and length together or not at all.
// usage: test_fixed_block WEIGHTS PROFILE_C512 PROFILE_C4096
#include "decoder_block.h"
#include "fixed_block.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static unsigned char *load(const char *path, size_t *bytes) {
    FILE *f = fopen(path, "rb");
    CHECK(f && !fseek(f, 0, SEEK_END));
    const long size = ftell(f);
    unsigned char *data = malloc((size_t)size);
    CHECK(data && !fseek(f, 0, SEEK_SET) && fread(data, 1, (size_t)size, f) == (size_t)size);
    fclose(f);
    *bytes = (size_t)size;
    return data;
}

static uint16_t output[896], again[896], k[4 * 128], v[4 * 128], k_before[4 * 128], v_before[4 * 128];
static float hidden[896];

int main(int argc, char **argv) {
    CHECK(argc == 4);
    size_t weight_bytes, short_bytes, long_bytes;
    unsigned char *weights = load(argv[1], &weight_bytes), *c512 = load(argv[2], &short_bytes),
                  *c4096 = load(argv[3], &long_bytes);
    struct fixed_block *block = (struct fixed_block *)1;
    CHECK(fixed_block_create(weights, weight_bytes - 4, c512, short_bytes, &block) == DECODER_BLOCK_ARGUMENT && !block);
    CHECK(fixed_block_create(weights, weight_bytes, c512, short_bytes - 2, &block) == DECODER_BLOCK_FORMAT && !block);
    c512[0] ^= 1;
    CHECK(fixed_block_create(weights, weight_bytes, c512, short_bytes, &block) == DECODER_BLOCK_FORMAT && !block);
    c512[0] ^= 1;
    weights[0] = 0x80;  // -128 is not a legal weight code.
    CHECK(fixed_block_create(weights, weight_bytes, c512, short_bytes, &block) == DECODER_BLOCK_FORMAT && !block);
    weights[0] = 1;

    CHECK(fixed_block_create(weights, weight_bytes, c512, short_bytes, &block) == DECODER_BLOCK_OK);
    for (int i = 0; i < 896; ++i) hidden[i] = (float)((i % 17) - 8) / 9.0f;
    CHECK(fixed_block_run(block, 1, 1, hidden, output) == DECODER_BLOCK_ARGUMENT && !fixed_block_length(block));
    CHECK(fixed_block_run(block, 0, 1, hidden, output) == DECODER_BLOCK_OK && fixed_block_length(block) == 1);
    CHECK(fixed_block_run(block, 1, 1, hidden, output) == DECODER_BLOCK_OK && fixed_block_length(block) == 2);
    fixed_block_read_kv(block, k_before, v_before);
    memcpy(again, output, sizeof output);

    const unsigned before = fixed_block_length(block);
    CHECK(fixed_block_run(block, before, 2, hidden, output) == DECODER_BLOCK_ARGUMENT);
    CHECK(fixed_block_length(block) == before && !memcmp(output, again, sizeof output));
    fixed_block_read_kv(block, k, v);
    CHECK(!memcmp(k, k_before, before * 128 * 2) && !memcmp(v, v_before, before * 128 * 2));
    CHECK(fixed_block_run(block, before, 512, hidden, output) == DECODER_BLOCK_ARGUMENT);
    CHECK(fixed_block_length(block) == before && !memcmp(output, again, sizeof output));
    fixed_block_read_kv(block, k, v);
    CHECK(!memcmp(k, k_before, before * 128 * 2) && !memcmp(v, v_before, before * 128 * 2));

    hidden[5] = NAN;
    CHECK(fixed_block_run(block, 2, 1, hidden, output) == DECODER_BLOCK_NONFINITE);
    hidden[5] = 0.5f;
    CHECK(fixed_block_run(block, 3, 1, hidden, output) == DECODER_BLOCK_ARGUMENT);
    CHECK(fixed_block_length(block) == 2 && !memcmp(output, again, sizeof output));
    fixed_block_read_kv(block, k, v);
    CHECK(!memcmp(k, k_before, 2 * 128 * 2) && !memcmp(v, v_before, 2 * 128 * 2));

    // The same history gives the same bytes again.
    CHECK(fixed_block_write_kv(block, 513, k, v) == DECODER_BLOCK_ARGUMENT && fixed_block_length(block) == 2);
    CHECK(fixed_block_write_kv(block, 1, k_before, v_before) == DECODER_BLOCK_OK);
    for (int i = 0; i < 896; ++i) hidden[i] = (float)((i % 17) - 8) / 9.0f;
    CHECK(fixed_block_run(block, 1, 1, hidden, output) == DECODER_BLOCK_OK && !memcmp(output, again, sizeof output));
    fixed_block_destroy(block);

    // A profile runs only inside its RoPE range.
    CHECK(fixed_block_create(weights, weight_bytes, c4096, long_bytes, &block) == DECODER_BLOCK_OK);
    CHECK(fixed_block_run(block, 0, 1, hidden, output) == DECODER_BLOCK_ARGUMENT && !fixed_block_length(block));
    fixed_block_destroy(block);
    puts("fixed block: PASS");
    return 0;
}
