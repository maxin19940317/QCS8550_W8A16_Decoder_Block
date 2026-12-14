#include "decoder_block.h"
#include "fixed_block.h"
#include "fixed_prefill.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *read_file(const char *path, size_t expected, size_t *found) {
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    if (fseek(file, 0, SEEK_END)) { fclose(file); return NULL; }
    const long length = ftell(file);
    if (length <= 0 || (expected && (size_t)length != expected) || fseek(file, 0, SEEK_SET)) {
        fclose(file); return NULL;
    }
    void *data = malloc((size_t)length);
    const int bad = !data || fread(data, 1, (size_t)length, file) != (size_t)length || fgetc(file) != EOF;
    if (fclose(file) || bad) { free(data); return NULL; }
    if (found) *found = (size_t)length;
    return data;
}

static int write_codes(const char *root, const char *name, const uint16_t *codes, size_t count) {
    char path[512];
    const int length = snprintf(path, sizeof(path), "%s/rep0.%s.u16", root, name);
    if (length <= 0 || (size_t)length >= sizeof(path)) return -1;
    FILE *file = fopen(path, "wb");
    if (!file) return -1;
    const int bad = fwrite(codes, sizeof(*codes), count, file) != count;
    return fclose(file) || bad ? -1 : 0;
}

static int write_identity(const char *root, const char *scope, const char *tensor, unsigned length) {
    char path[512];
    const int path_length = snprintf(path, sizeof(path), "%s/identity.tsv", root);
    if (path_length <= 0 || (size_t)path_length >= sizeof(path)) return -1;
    FILE *file = fopen(path, "wb");
    if (!file) return -1;
    int bad = fprintf(file, "scope\t%s\ncommitted_length\t%u\n", scope, length) < 0;
    if (tensor) bad |= fprintf(file, "tensor\t%s\n", tensor) < 0;
    return fclose(file) || bad ? -1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    const char *output = argv[1];
    size_t profile_bytes = 0;
    void *weights = read_file(argv[2], DECODER_BLOCK_WEIGHT_BYTES, NULL);
    void *profile = read_file(argv[3], 0, &profile_bytes);
    float *hidden = read_file(argv[4], (size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_HIDDEN * sizeof(float), NULL);
    float *next = read_file(argv[5], (size_t)DECODER_BLOCK_HIDDEN * sizeof(float), NULL);
    struct fixed_block *block = NULL;
    uint16_t *prefill = malloc((size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_HIDDEN * sizeof(*prefill));
    uint16_t *next_out = malloc((size_t)DECODER_BLOCK_HIDDEN * sizeof(*next_out));
    uint16_t *key = malloc((size_t)(DECODER_BLOCK_BATCH + 1) * DECODER_BLOCK_KV * sizeof(*key));
    uint16_t *value = malloc((size_t)(DECODER_BLOCK_BATCH + 1) * DECODER_BLOCK_KV * sizeof(*value));
    uint16_t *dump = NULL;
    int rc = 1;
    if (!weights || !profile || !hidden || !next || !prefill || !next_out || !key || !value) {
        fprintf(stderr, "FIXED_T512_SIM allocation failed\n");
        goto done;
    }
    int status = fixed_block_create(weights, DECODER_BLOCK_WEIGHT_BYTES, profile, profile_bytes, &block);
    if (status) {
        fprintf(stderr, "FIXED_T512_SIM create failed status=%d\n", status);
        goto done;
    }
#ifdef FIXED_T512_CREATE_ONLY
    printf("FIXED_T512_SIM create status=0 PASS\n");
    rc = 0;
    goto done;
#endif
    status = fixed_block_run(block, 0, DECODER_BLOCK_BATCH, hidden, prefill);
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
    if (status != DECODER_BLOCK_DIAGNOSTIC_STOP || fixed_block_length(block) != 0) {
        fprintf(stderr, "FIXED_T512_SIM partial failed status=%d length=%u\n",
                status, fixed_block_length(block));
        goto done;
    }
    dump = malloc((size_t)FIXED_T512_DUMP_CODES * sizeof(*dump));
    if (!dump) {
        fprintf(stderr, "FIXED_T512_SIM dump allocation failed\n");
        goto done;
    }
    status = fixed_block_read_dump(block, dump, FIXED_T512_DUMP_CODES);
    if (status) {
        fprintf(stderr, "FIXED_T512_SIM dump failed status=%d\n", status);
        goto done;
    }
    if (write_codes(output, "prefill." FIXED_T512_DUMP_NAME, dump, FIXED_T512_DUMP_CODES) ||
        write_identity(output, "partial", "prefill." FIXED_T512_DUMP_NAME, 0)) goto done;
    printf("FIXED_T512_SIM tensor=%s scope=partial codes=%u committed_length=0 PASS\n",
           FIXED_T512_DUMP_NAME, (unsigned)FIXED_T512_DUMP_CODES);
    rc = 0;
    goto done;
#else
    if (status || fixed_block_length(block) != DECODER_BLOCK_BATCH) {
        fprintf(stderr, "FIXED_T512_SIM prefill failed status=%d length=%u\n",
                status, fixed_block_length(block));
        goto done;
    }
    fixed_block_read_kv(block, key, value);
    if (write_codes(output, "final.prefill.hidden_out", prefill,
                    (size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_HIDDEN) ||
        write_codes(output, "final.prefill.k", key, (size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_KV) ||
        write_codes(output, "final.prefill.v", value, (size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_KV)) goto done;
    status = fixed_block_run(block, DECODER_BLOCK_BATCH, 1, next, next_out);
    if (status || fixed_block_length(block) != DECODER_BLOCK_BATCH + 1) {
        fprintf(stderr, "FIXED_T512_SIM next failed status=%d length=%u\n",
                status, fixed_block_length(block));
        goto done;
    }
    fixed_block_read_kv(block, key, value);
    if (write_codes(output, "final.next.hidden_out", next_out, DECODER_BLOCK_HIDDEN) ||
        write_codes(output, "final.next.k", key + (size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_KV,
                    DECODER_BLOCK_KV) ||
        write_codes(output, "final.next.v", value + (size_t)DECODER_BLOCK_BATCH * DECODER_BLOCK_KV,
                    DECODER_BLOCK_KV)) goto done;
    char lengths_path[512];
    if (snprintf(lengths_path, sizeof(lengths_path), "%s/lengths.tsv", output) <= 0) goto done;
    FILE *lengths = fopen(lengths_path, "wb");
    if (!lengths) goto done;
    const int bad = fprintf(lengths, "phase\tlength\nprefill\t512\nnext\t513\n") < 0;
    if (fclose(lengths) || bad) goto done;
    if (write_identity(output, "full", NULL, DECODER_BLOCK_BATCH + 1)) goto done;
    printf("FIXED_T512_SIM scope=full lengths=512,513 PASS\n");
    rc = 0;
#endif
done:
    fixed_block_destroy(block);
    free(dump); free(value); free(key); free(next_out); free(prefill);
    free(next); free(hidden); free(profile); free(weights);
    return rc;
}
