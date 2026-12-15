#include "decoder_block.h"
#include "fixed_block.h"
#include "fixed_prefill.h"

#include <stdio.h>
#include <stdlib.h>

static void *read_file(const char *path, size_t expected, size_t *found) {
    FILE *file = fopen(path, "rb");
    if (!file || fseek(file, 0, SEEK_END)) return NULL;
    const long end = ftell(file);
    if (end <= 0 || (expected && (size_t)end != expected) || fseek(file, 0, SEEK_SET)) {
        fclose(file);
        return NULL;
    }
    void *data = malloc((size_t)end);
    const int bad = !data || fread(data, 1, (size_t)end, file) != (size_t)end || fgetc(file) != EOF;
    if (fclose(file) || bad) { free(data); return NULL; }
    if (found) *found = (size_t)end;
    return data;
}

static int write_dump(const char *root, const uint16_t *codes) {
    char path[512];
    const int length = snprintf(path, sizeof(path), "%s/rep0.next.%s.u16", root, FIXED_NEXT_DUMP_NAME);
    if (length <= 0 || (size_t)length >= sizeof(path)) return -1;
    FILE *file = fopen(path, "wb");
    if (!file) return -1;
    const int bad = fwrite(codes, sizeof(*codes), FIXED_NEXT_DUMP_CODES, file) != FIXED_NEXT_DUMP_CODES;
    return fclose(file) || bad ? -1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 7) return 2;
    size_t profile_bytes = 0;
    void *weights = read_file(argv[2], DECODER_BLOCK_WEIGHT_BYTES, NULL);
    void *profile = read_file(argv[3], 0, &profile_bytes);
    float *hidden = read_file(argv[4], (size_t)DECODER_BLOCK_HIDDEN * sizeof(*hidden), NULL);
    uint16_t *key = read_file(argv[5], (size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_KV * sizeof(*key), NULL);
    uint16_t *value = read_file(argv[6], (size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_KV * sizeof(*value), NULL);
    uint16_t *dump = malloc((size_t)FIXED_NEXT_DUMP_CODES * sizeof(*dump));
    uint16_t output[DECODER_BLOCK_HIDDEN];
    struct fixed_block *block = NULL;
    int rc = 1;
    if (!weights || !profile || !hidden || !key || !value || !dump) goto done;
    if (fixed_block_create(weights, DECODER_BLOCK_WEIGHT_BYTES, profile, profile_bytes, &block) ||
        fixed_block_write_kv(block, DECODER_BLOCK_BATCH, key, value) ||
        fixed_block_run(block, DECODER_BLOCK_BATCH, 1, hidden, output) != DECODER_BLOCK_DIAGNOSTIC_STOP ||
        fixed_block_length(block) != DECODER_BLOCK_BATCH ||
        fixed_block_read_dump(block, dump, FIXED_NEXT_DUMP_CODES) || write_dump(argv[1], dump)) goto done;
    printf("FIXED_NEXT_DIAG tensor=%s codes=%u committed_length=512 PASS\n",
           FIXED_NEXT_DUMP_NAME, (unsigned)FIXED_NEXT_DUMP_CODES);
    rc = 0;
done:
    fixed_block_destroy(block);
    free(dump); free(value); free(key); free(hidden); free(profile); free(weights);
    return rc;
}
