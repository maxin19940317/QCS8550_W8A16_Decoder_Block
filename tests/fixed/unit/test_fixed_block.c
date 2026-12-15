// The C route commits output, KV and length together or not at all.
// usage: test_fixed_block WEIGHTS PROFILE_C512 PROFILE_C4096 [PROFILE_T512]
#include "decoder_block.h"
#include "fixed_block.h"
#ifdef DECODER_BLOCK_FIXED_T512
#include "fixed_prefill.h"
#endif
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
#ifdef DECODER_BLOCK_FIXED_T512
    CHECK(argc == 6);
#else
    CHECK(argc == 4);
#endif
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
#ifdef DECODER_BLOCK_FIXED_T512
    size_t t512_bytes, bad_t512_bytes;
    unsigned char *t512 = load(argv[4], &t512_bytes);
    unsigned char *bad_t512 = load(argv[5], &bad_t512_bytes);
    CHECK(fixed_block_create(weights, weight_bytes, bad_t512, bad_t512_bytes, &block) == DECODER_BLOCK_FORMAT);
    CHECK(fixed_block_create(weights, weight_bytes, t512, t512_bytes, &block) == DECODER_BLOCK_OK);
    static float hidden512[512 * 896], hidden_next[896];
    static uint16_t output512[512 * 896], output512_before[512 * 896], output_next[896];
    memset(output512, 0x5a, sizeof output512);
    memcpy(output512_before, output512, sizeof output512);
    CHECK(fixed_block_run(block, 1, 512, hidden512, output512) == DECODER_BLOCK_ARGUMENT);
    CHECK(!fixed_block_length(block) && !memcmp(output512, output512_before, sizeof output512));
    uint16_t one_key[128] = {0}, one_value[128] = {0};
    CHECK(fixed_block_write_kv(block, 1, one_key, one_value) == DECODER_BLOCK_OK);
    const uint64_t nonempty_digest = fixed_block_test_state_digest(block);
    CHECK(fixed_block_run(block, 0, 512, hidden512, output512) == DECODER_BLOCK_ARGUMENT);
    CHECK(fixed_block_length(block) == 1 && fixed_block_test_state_digest(block) == nonempty_digest);
    CHECK(!memcmp(output512, output512_before, sizeof output512));
    CHECK(fixed_block_truncate(block, 0) == DECODER_BLOCK_OK);
    for (int i = 0; i < 3; ++i) {
        static const int tile[] = {0, 3, 7};
        static const int stage[] = {FIXED_PREFILL_STAGE_QKV, FIXED_PREFILL_STAGE_AV, FIXED_PREFILL_STAGE_DOWN};
        const uint64_t before_digest = fixed_block_test_state_digest(block);
        fixed_prefill_test_fail_stage(tile[i], stage[i]);
        CHECK(fixed_block_run(block, 0, 512, hidden512, output512) == DECODER_BLOCK_RESOURCE);
        CHECK(!fixed_block_length(block));
        CHECK(fixed_block_test_state_digest(block) == before_digest);
        CHECK(!memcmp(output512, output512_before, sizeof output512));
    }
    fixed_prefill_test_fail_stage(-1, -1);
    CHECK(fixed_block_run(block, 0, 512, hidden512, output512) == DECODER_BLOCK_OK);
    CHECK(fixed_block_length(block) == 512);
#ifdef DECODER_BLOCK_FIXED_NEXT_DUMP
    memset(output_next, 0x5a, sizeof output_next);
    static uint16_t output_next_before[896];
    memcpy(output_next_before, output_next, sizeof output_next);
    const uint64_t before_next_digest = fixed_block_test_state_digest(block);
    CHECK(fixed_block_run(block, 512, 1, hidden_next, output_next) == DECODER_BLOCK_DIAGNOSTIC_STOP);
    CHECK(fixed_block_length(block) == 512);
    CHECK(fixed_block_test_state_digest(block) == before_next_digest);
    CHECK(!memcmp(output_next, output_next_before, sizeof output_next));
    static uint16_t next_dump[FIXED_NEXT_DUMP_CODES];
    CHECK(fixed_block_read_dump(block, next_dump, FIXED_NEXT_DUMP_CODES) == DECODER_BLOCK_OK);
#else
    CHECK(fixed_block_run(block, 512, 1, hidden_next, output_next) == DECODER_BLOCK_OK);
    CHECK(fixed_block_length(block) == 513);
#endif
    fixed_block_destroy(block);
    free(bad_t512);
    free(t512);
#endif
    puts("fixed block: PASS");
    return 0;
}
