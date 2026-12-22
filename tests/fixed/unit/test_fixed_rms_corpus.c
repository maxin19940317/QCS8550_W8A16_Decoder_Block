/* Reuse the existing checked profile reader, not its reference output. */
#define main rms_reference_main
#include "test_fixed_rmsnorm_exact.c"
#undef main

static double gamma_values[WIDTH], bias_values[WIDTH];
static float gamma_float[WIDTH] __attribute__((aligned(128)));
static float bias_float[WIDTH] __attribute__((aligned(128)));

int main(int argc, char **argv) {
    CHECK(argc == 3 || argc == 4);
    size_t bytes;
    uint8_t *profile = read_file(argv[1], 0, &bytes);
    float *hidden = read_file(argv[2], COUNT * sizeof(float), NULL);
    uint16_t *input = malloc(COUNT * sizeof(*input));
    uint16_t *actual = malloc(COUNT * sizeof(*actual));
    uint16_t *expected = malloc(COUNT * sizeof(*expected));
    CHECK(input && actual && expected);
    const struct fixed_encoding in = find_encoding(profile, bytes, "hidden_in", 2);
    const struct fixed_encoding out = find_encoding(profile, bytes, "rms1", 2);
    struct fixed_encoding ge, be;
    const uint8_t *g = find_constant(profile, bytes, "rms1_gamma", 1, WIDTH, &ge);
    const uint8_t *b = find_constant(profile, bytes, "rms1_bias_reshape", 3, WIDTH, &be);
    for (size_t i = 0; i < WIDTH; ++i) {
        int32_t code;
        memcpy(&code, b + 4 * i, sizeof code);
        gamma_values[i] = ((double)g[i] + ge.offset) * ge.scale;
        bias_values[i] = ((double)code + be.offset) * be.scale;
        gamma_float[i] = (float)gamma_values[i];
#ifdef DECODER_BLOCK_FIXED_T512_RMS_CENTERED
        bias_float[i] = (float)(bias_values[i] / out.scale);
#else
        bias_float[i] = (float)(bias_values[i] / out.scale - out.offset);
#endif
    }
    const double epsilon = get64f(profile + 32);
    CHECK(fixed_prefill_encode_rows(hidden, ROWS, WIDTH, in, input) == 0);
    for (size_t row = 0; row < ROWS; ++row)
        CHECK(fixed_rmsnorm(input + row * WIDTH, in, gamma_values, bias_values,
                            WIDTH, epsilon, out, expected + row * WIDTH) == 0);
    const struct fixed_prefill_rms_work work = {input, gamma_values, bias_values,
        gamma_float, bias_float, in, out, epsilon, actual};
    CHECK(fixed_prefill_rms_part(&work, 0, ROWS) == 0);
    compare_codes("RMS_CORPUS", actual, expected, COUNT);
    free(expected); free(actual); free(input); free(hidden); free(profile);
    puts("RMS_CORPUS_UNIT PASS rows=512 codes=458752");
    if (argc == 4) {
        FILE *report = fopen(argv[3], "wb");
        CHECK(report != NULL);
        const int written = fprintf(report,
            "RMS_CORPUS_UNIT PASS rows=512 codes=458752 mismatched=0 centered=%d target_hvx=%d\n",
#ifdef DECODER_BLOCK_FIXED_T512_RMS_CENTERED
            1,
#else
            0,
#endif
#ifdef __HVX__
            1
#else
            0
#endif
        );
        const int closed = fclose(report);
        CHECK(written > 0 && closed == 0);
    }
    return 0;
}
