#include "fixed_kernels.h"
#include "fixed_prefill_kernels.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

enum { ROWS = 512, WIDTH = 896, COUNT = ROWS * WIDTH, HEADER_BYTES = 40,
       ENCODING_BYTES = 48, CONSTANT_BYTES = 56 };

static uint32_t get32(const uint8_t *p) {
    uint32_t value;
    memcpy(&value, p, sizeof value);
    return value;
}

static double get64f(const uint8_t *p) {
    double value;
    memcpy(&value, p, sizeof value);
    return value;
}

static void *read_file(const char *path, size_t expected, size_t *bytes) {
    FILE *file = fopen(path, "rb");
    CHECK(file != NULL && fseek(file, 0, SEEK_END) == 0);
    const long end = ftell(file);
    CHECK(end >= 0 && fseek(file, 0, SEEK_SET) == 0);
    void *data = malloc((size_t)end ? (size_t)end : 1);
    CHECK(data != NULL && fread(data, 1, (size_t)end, file) == (size_t)end);
    CHECK(fgetc(file) == EOF && fclose(file) == 0);
    if (expected) CHECK((size_t)end == expected);
    if (bytes) *bytes = (size_t)end;
    return data;
}

static void write_file(const char *path, const void *data, size_t bytes) {
    FILE *file = fopen(path, "wb");
    CHECK(file != NULL && fwrite(data, 1, bytes, file) == bytes && fclose(file) == 0);
}

static int named(const uint8_t *record, const char *name) {
    const size_t length = strlen(name);
    return length < 32 && !memcmp(record, name, length) && record[length] == 0;
}

static struct fixed_encoding find_encoding(const uint8_t *profile, size_t bytes, const char *name, uint32_t graph) {
    CHECK(bytes >= HEADER_BYTES && !memcmp(profile, "QFX1", 4));
    const uint32_t count = get32(profile + 20);
    CHECK(count <= 256 && bytes >= HEADER_BYTES + (size_t)count * ENCODING_BYTES);
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *record = profile + HEADER_BYTES + (size_t)i * ENCODING_BYTES;
        if (named(record, name) && get32(record + 44) == graph)
            return (struct fixed_encoding){get64f(record + 32), (int32_t)get32(record + 40)};
    }
    CHECK(0);
    return (struct fixed_encoding){0};
}

static const uint8_t *constant_table(const uint8_t *profile) {
    return profile + HEADER_BYTES + (size_t)get32(profile + 20) * ENCODING_BYTES;
}

static const uint8_t *find_constant(const uint8_t *profile, size_t bytes, const char *name,
                                    uint32_t dtype, uint32_t count, struct fixed_encoding *encoding) {
    const uint8_t *record = constant_table(profile);
    const uint8_t *end = profile + bytes;
    for (uint32_t i = 0; i < get32(profile + 24); ++i) {
        CHECK((size_t)(end - record) >= CONSTANT_BYTES);
        const uint32_t type = get32(record + 32), elements = get32(record + 36);
        CHECK(type >= 1 && type <= 3);
        const size_t item = (size_t)1 << (type - 1);
        const size_t payload = (size_t)elements * item;
        CHECK(payload <= (size_t)(end - record - CONSTANT_BYTES));
        if (named(record, name)) {
            CHECK(type == dtype && elements == count);
            *encoding = (struct fixed_encoding){get64f(record + 40), (int32_t)get32(record + 48)};
            return record + CONSTANT_BYTES;
        }
        record += CONSTANT_BYTES + ((payload + 7) & ~(size_t)7);
    }
    CHECK(0);
    return NULL;
}

static void compare_codes(const char *name, const uint16_t *actual, const uint16_t *expected, size_t count) {
    size_t mismatched = 0, first = count;
    unsigned maximum = 0;
    for (size_t i = 0; i < count; ++i) {
        if (actual[i] != expected[i]) {
            const unsigned difference = actual[i] > expected[i] ? actual[i] - expected[i] : expected[i] - actual[i];
            if (first == count) first = i;
            if (difference > maximum) maximum = difference;
            ++mismatched;
        }
    }
    fprintf(stderr, "%s mismatched=%zu count=%zu max=%u", name, mismatched, count, maximum);
    if (mismatched) fprintf(stderr, " first=%zu expected=%u actual=%u", first, expected[first], actual[first]);
    fputc('\n', stderr);
    CHECK(mismatched == 0);
}

int main(int argc, char **argv) {
    CHECK(argc == 4 || argc == 5);
    size_t profile_bytes = 0;
    const uint8_t *profile = read_file(argv[1], 0, &profile_bytes);
    const float *hidden = read_file(argv[2], COUNT * sizeof(float), NULL);
    const uint16_t *expected = read_file(argv[3], COUNT * sizeof(uint16_t), NULL);
    uint16_t *input = malloc(COUNT * sizeof *input), *actual = malloc(COUNT * sizeof *actual);
    double *gamma = malloc(WIDTH * sizeof *gamma), *bias = malloc(WIDTH * sizeof *bias);
    CHECK(input && actual && gamma && bias);

    const struct fixed_encoding in = find_encoding(profile, profile_bytes, "hidden_in", 2);
    const struct fixed_encoding out = find_encoding(profile, profile_bytes, "rms1", 2);
    struct fixed_encoding gamma_encoding, bias_encoding;
    const uint8_t *gamma_codes = find_constant(profile, profile_bytes, "rms1_gamma", 1, WIDTH, &gamma_encoding);
    const uint8_t *bias_codes = find_constant(profile, profile_bytes, "rms1_bias_reshape", 3, WIDTH, &bias_encoding);
    for (size_t i = 0; i < WIDTH; ++i) {
        int32_t code;
        memcpy(&code, bias_codes + 4 * i, sizeof code);
        gamma[i] = ((double)gamma_codes[i] + gamma_encoding.offset) * gamma_encoding.scale;
        bias[i] = ((double)code + bias_encoding.offset) * bias_encoding.scale;
    }
    CHECK(fixed_prefill_encode_rows(hidden, ROWS, WIDTH, in, input) == 0);
    const double epsilon = get64f(profile + 32);
    for (size_t row = 0; row < ROWS; ++row)
        CHECK(fixed_rmsnorm(input + row * WIDTH, in, gamma, bias, WIDTH, epsilon,
                            out, actual + row * WIDTH) == 0);
    for (size_t at_index = 907; at_index <= 4736; at_index += 3829) {
        const size_t row = at_index / WIDTH, column = at_index % WIDTH;
        double sum = 0;
        for (size_t i = 0; i < WIDTH; ++i) {
            const double value = ((double)input[row * WIDTH + i] + in.offset) * in.scale;
            sum += value * value;
        }
        const double value = ((double)input[at_index] + in.offset) * in.scale;
        const double mean = sum / WIDTH, root = sqrt(mean + epsilon);
        const double product = value / root * gamma[column];
        const double unrounded = (product + bias[column]) / out.scale - out.offset;
        fprintf(stderr, "RMS1_TRACE index=%zu input_f32=%.17g input_code=%u input=%.17g "
                "sum=%.17g mean=%.17g epsilon=%.17g sqrt=%.17g rsqrt=%.17g "
                "gamma=%.17g product=%.17g bias=%.17g lower=%.17g scale=%.17g "
                "offset=%d unrounded=%.17g floor=%.17g expected=%u actual=%u\n",
                at_index, (double)hidden[at_index], input[at_index], value, sum, mean, epsilon,
                root, 1.0 / root, gamma[column], product, bias[column], out.offset * out.scale,
                out.scale, (int)out.offset, unrounded, floor(unrounded), expected[at_index], actual[at_index]);
    }
    if (argc == 5) write_file(argv[4], actual, COUNT * sizeof *actual);
    compare_codes("RMS1_REAL", actual, expected, COUNT);

    uint16_t sentinel[WIDTH], before[WIDTH];
    for (size_t i = 0; i < WIDTH; ++i) sentinel[i] = before[i] = 0x5a5a;
    CHECK(fixed_rmsnorm(NULL, in, gamma, bias, WIDTH, epsilon, out, sentinel) != 0);
    CHECK(!memcmp(sentinel, before, sizeof sentinel));
    CHECK(fixed_rmsnorm(input, in, gamma, bias, 0, epsilon, out, sentinel) != 0);
    CHECK(!memcmp(sentinel, before, sizeof sentinel));
    CHECK(fixed_rmsnorm(input, in, gamma, bias, WIDTH, -epsilon, out, sentinel) != 0);
    CHECK(!memcmp(sentinel, before, sizeof sentinel));
    struct fixed_encoding invalid = out;
    invalid.scale = 0;
    CHECK(fixed_rmsnorm(input, in, gamma, bias, WIDTH, epsilon, invalid, sentinel) != 0);
    CHECK(!memcmp(sentinel, before, sizeof sentinel));
    const double saved = gamma[17];
    gamma[17] = NAN;
    CHECK(fixed_rmsnorm(input, in, gamma, bias, WIDTH, epsilon, out, sentinel) != 0);
    CHECK(!memcmp(sentinel, before, sizeof sentinel));
    gamma[17] = saved;
    const double saved_bias = bias[23];
    bias[23] = INFINITY;
    CHECK(fixed_rmsnorm(input, in, gamma, bias, WIDTH, epsilon, out, sentinel) != 0);
    CHECK(!memcmp(sentinel, before, sizeof sentinel));
    bias[23] = saved_bias;

    free(bias);
    free(gamma);
    free(actual);
    free(input);
    free((void *)expected);
    free((void *)hidden);
    free((void *)profile);
    puts("FIXED_RMSNORM_EXACT PASS");
    return 0;
}
