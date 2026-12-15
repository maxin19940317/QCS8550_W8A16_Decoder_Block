#include "fixed_kernels.h"
#include "fixed_prefill_kernels.h"

#include <stdio.h>
#include <stdlib.h>

enum { CODES = 4864, TABLE_CODES = 65536 };

static uint16_t *load(const char *path, size_t count) {
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;
    uint16_t *codes = malloc(count * sizeof(*codes));
    const int bad = !codes || fread(codes, sizeof(*codes), count, file) != count || fgetc(file) != EOF;
    if (fclose(file) || bad) { free(codes); return NULL; }
    return codes;
}

static struct fixed_encoding encoding(char **argv, int at) {
    return (struct fixed_encoding){strtod(argv[at], NULL), (int32_t)strtol(argv[at + 1], NULL, 10)};
}

int main(int argc, char **argv) {
    if (argc != 14) return 2;
    uint16_t *gate = load(argv[1], CODES), *up = load(argv[2], CODES), *expected = load(argv[3], CODES);
    uint16_t *table = malloc(TABLE_CODES * sizeof(*table));
    uint16_t *table_reference = malloc(TABLE_CODES * sizeof(*table_reference));
    uint16_t *actual = malloc(CODES * sizeof(*actual));
    if (!gate || !up || !expected || !table || !table_reference || !actual) return 2;
    const struct fixed_encoding gate_encoding = encoding(argv, 4);
    const struct fixed_encoding sigmoid_encoding = encoding(argv, 6);
    const struct fixed_encoding silu_encoding = encoding(argv, 8);
    const struct fixed_encoding up_encoding = encoding(argv, 10);
    const struct fixed_encoding product_encoding = encoding(argv, 12);

    fixed_silu_table(gate_encoding, sigmoid_encoding, silu_encoding, table);
    if (fixed_prefill_silu_table(gate_encoding, sigmoid_encoding, silu_encoding,
                                 table_reference, TABLE_CODES)) return 2;
    size_t table_mismatched = 0, table_first = 0;
    for (size_t i = 0; i < TABLE_CODES; ++i)
        if (table[i] != table_reference[i]) {
            if (!table_mismatched) table_first = i;
            ++table_mismatched;
        }

    fixed_swiglu(gate, up, table, silu_encoding, up_encoding, product_encoding, CODES, actual);
    size_t mismatched = 0, first = 0;
    unsigned max_delta = 0;
    for (size_t i = 0; i < CODES; ++i)
        if (actual[i] != expected[i]) {
            const unsigned delta = actual[i] > expected[i] ? actual[i] - expected[i] : expected[i] - actual[i];
            if (!mismatched) first = i;
            if (delta > max_delta) max_delta = delta;
            ++mismatched;
        }
    printf("SILU_TABLE mismatched=%zu count=%u first=%zu\n", table_mismatched, TABLE_CODES, table_first);
    printf("NEXT_SWIGLU mismatched=%zu count=%u first=%zu expected=%u actual=%u max=%u\n",
           mismatched, CODES, first, mismatched ? expected[first] : 0, mismatched ? actual[first] : 0, max_delta);
    free(actual); free(table_reference); free(table); free(expected); free(up); free(gate);
    return table_mismatched || mismatched;
}
