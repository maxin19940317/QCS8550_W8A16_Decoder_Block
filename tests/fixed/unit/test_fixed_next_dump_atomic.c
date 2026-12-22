#include "decoder_block.h"
#include "fixed_block.h"
#include "fixed_prefill.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static void *load(const char *path, size_t *bytes) {
    FILE *file = fopen(path, "rb");
    if (!file || fseek(file, 0, SEEK_END)) return NULL;
    const long end = ftell(file);
    if (end <= 0 || fseek(file, 0, SEEK_SET)) { fclose(file); return NULL; }
    void *data = malloc((size_t)end);
    if (!data || fread(data, 1, (size_t)end, file) != (size_t)end || fclose(file)) {
        free(data);
        return NULL;
    }
    *bytes = (size_t)end;
    return data;
}

int main(int argc, char **argv) {
    CHECK(argc == 3);
    size_t weight_bytes = 0, profile_bytes = 0;
    void *weights = load(argv[1], &weight_bytes);
    void *profile = load(argv[2], &profile_bytes);
    CHECK(weights && profile);

    static uint16_t key[DECODER_BLOCK_BATCH * DECODER_BLOCK_KV];
    static uint16_t value[DECODER_BLOCK_BATCH * DECODER_BLOCK_KV];
    static uint16_t key_after[DECODER_BLOCK_BATCH * DECODER_BLOCK_KV];
    static uint16_t value_after[DECODER_BLOCK_BATCH * DECODER_BLOCK_KV];
    static uint16_t output[DECODER_BLOCK_HIDDEN];
    static uint16_t output_before[DECODER_BLOCK_HIDDEN];
    static uint16_t dump[FIXED_NEXT_DUMP_CODES];
    static float hidden[DECODER_BLOCK_HIDDEN];
    for (size_t i = 0; i < sizeof(key) / sizeof(*key); ++i) {
        key[i] = (uint16_t)(1000u + i * 17u);
        value[i] = (uint16_t)(50000u - i * 11u);
    }
    for (size_t i = 0; i < DECODER_BLOCK_HIDDEN; ++i) hidden[i] = (float)((int)(i % 29) - 14) / 15.0f;
    memset(output, 0x5a, sizeof(output));
    memcpy(output_before, output, sizeof(output));

    struct fixed_block *block = NULL;
    CHECK(fixed_block_create(weights, weight_bytes, profile, profile_bytes, &block) == DECODER_BLOCK_OK);
    CHECK(fixed_block_write_kv(block, DECODER_BLOCK_BATCH, key, value) == DECODER_BLOCK_OK);
    CHECK(fixed_block_length(block) == DECODER_BLOCK_BATCH);
    const uint64_t before = fixed_block_test_state_digest(block);

    memset(dump, 0x69, sizeof(dump));
    CHECK(fixed_block_read_dump(block, dump, FIXED_NEXT_DUMP_CODES) == DECODER_BLOCK_ARGUMENT);
    CHECK(fixed_block_run(block, DECODER_BLOCK_BATCH - 1, 1, hidden, output) == DECODER_BLOCK_ARGUMENT);
    CHECK(fixed_block_run(block, DECODER_BLOCK_BATCH, 1, hidden, output) == DECODER_BLOCK_DIAGNOSTIC_STOP);
    CHECK(fixed_block_length(block) == DECODER_BLOCK_BATCH);
    CHECK(fixed_block_test_state_digest(block) == before);
    CHECK(!memcmp(output, output_before, sizeof(output)));
    fixed_block_read_kv(block, key_after, value_after);
    CHECK(!memcmp(key, key_after, sizeof(key)));
    CHECK(!memcmp(value, value_after, sizeof(value)));
    CHECK(fixed_block_read_dump(block, dump, FIXED_NEXT_DUMP_CODES - 1) == DECODER_BLOCK_ARGUMENT);
    for (size_t i = 0; i < FIXED_NEXT_DUMP_CODES; ++i) CHECK(dump[i] == 0x6969);
    CHECK(fixed_block_read_dump(block, dump, FIXED_NEXT_DUMP_CODES) == DECODER_BLOCK_OK);

    fixed_block_destroy(block);
    free(profile);
    free(weights);
    printf("fixed next dump atomic: tensor=%s codes=%u PASS\n",
           FIXED_NEXT_DUMP_NAME, (unsigned)FIXED_NEXT_DUMP_CODES);
    return 0;
}
