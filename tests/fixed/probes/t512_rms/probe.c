#include "fixed_kernels.h"
#include "fixed_prefill_kernels.h"
#include "HAP_perf.h"
#include "guarded.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef RMS_HVX_PROBE
#include "hvx_output.h"
#endif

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
    CHECK(file && !fseek(file, 0, SEEK_END));
    const long end = ftell(file);
    CHECK(end >= 0 && !fseek(file, 0, SEEK_SET));
    void *data = malloc((size_t)end ? (size_t)end : 1);
    CHECK(data && fread(data, 1, (size_t)end, file) == (size_t)end);
    CHECK(fgetc(file) == EOF && !fclose(file));
    if (expected) CHECK((size_t)end == expected);
    if (bytes) *bytes = (size_t)end;
    return data;
}

static int named(const uint8_t *record, const char *name) {
    const size_t length = strlen(name);
    return length < 32 && !memcmp(record, name, length) && !record[length];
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

static const uint8_t *find_constant(const uint8_t *profile, size_t bytes, const char *name,
                                    uint32_t dtype, uint32_t count, struct fixed_encoding *encoding) {
    const size_t offset = HEADER_BYTES + (size_t)get32(profile + 20) * ENCODING_BYTES;
    CHECK(offset <= bytes);
    const uint8_t *record = profile + offset, *end = profile + bytes;
    for (uint32_t i = 0; i < get32(profile + 24); ++i) {
        CHECK((size_t)(end - record) >= CONSTANT_BYTES);
        const uint32_t type = get32(record + 32), elements = get32(record + 36);
        CHECK(type >= 1 && type <= 3);
        const size_t payload = (size_t)elements * ((size_t)1 << (type - 1));
        CHECK(payload <= (size_t)(end - record - CONSTANT_BYTES));
        if (named(record, name)) {
            CHECK(type == dtype && elements == count);
            *encoding = (struct fixed_encoding){get64f(record + 40), (int32_t)get32(record + 48)};
            return record + CONSTANT_BYTES;
        }
        const size_t aligned = (payload + 7) & ~(size_t)7;
        CHECK(aligned <= (size_t)(end - record - CONSTANT_BYTES));
        record += CONSTANT_BYTES + aligned;
    }
    CHECK(0);
    return NULL;
}

struct fixture {
    uint16_t *input, *expected, *control, *split, *guarded;
    double gamma[WIDTH], bias[WIDTH], roots[ROWS];
#ifdef RMS_HVX_PROBE
    float gamma_f[WIDTH], bias_f[WIDTH];
    uint16_t *hvx;
#endif
    struct fixed_encoding in, out;
    double epsilon;
};

static void path_join(char *path, size_t capacity, const char *dir, const char *name) {
    const int n = snprintf(path, capacity, "%s/%s", dir, name);
    CHECK(n > 0 && (size_t)n < capacity);
}

static void prepare(struct fixture *f, const uint8_t *profile, size_t bytes,
                    const char *input_name, const char *output_name,
                    const char *gamma_name, const char *bias_name) {
    struct fixed_encoding ge, be;
    const uint8_t *g = find_constant(profile, bytes, gamma_name, 1, WIDTH, &ge);
    const uint8_t *b = find_constant(profile, bytes, bias_name, 3, WIDTH, &be);
    f->in = find_encoding(profile, bytes, input_name, 2);
    f->out = find_encoding(profile, bytes, output_name, 2);
    f->epsilon = get64f(profile + 32);
    for (size_t i = 0; i < WIDTH; ++i) {
        int32_t code;
        memcpy(&code, b + 4 * i, sizeof code);
        f->gamma[i] = ((double)g[i] + ge.offset) * ge.scale;
        f->bias[i] = ((double)code + be.offset) * be.scale;
#ifdef RMS_HVX_PROBE
        f->gamma_f[i] = (float)f->gamma[i];
        f->bias_f[i] = (float)(f->bias[i] / f->out.scale - f->out.offset);
#endif
    }
}

static uint64_t control(struct fixture *f) {
    const uint64_t start = HAP_perf_get_qtimer_count();
    for (size_t row = 0; row < ROWS; ++row)
        CHECK(!fixed_rmsnorm(f->input + row * WIDTH, f->in, f->gamma, f->bias,
                             WIDTH, f->epsilon, f->out, f->control + row * WIDTH));
    return HAP_perf_get_qtimer_count() - start;
}

static uint64_t reduce(struct fixture *f) {
    const uint64_t start = HAP_perf_get_qtimer_count();
    for (size_t row = 0; row < ROWS; ++row) {
        double sum = 0;
        for (size_t i = 0; i < WIDTH; ++i) {
            const double value = ((double)f->input[row * WIDTH + i] + f->in.offset) * f->in.scale;
            sum += value * value;
        }
        f->roots[row] = sqrt(sum / (double)WIDTH + f->epsilon);
        CHECK(isfinite(f->roots[row]) && f->roots[row] > 0);
    }
    return HAP_perf_get_qtimer_count() - start;
}

static uint64_t original_output(struct fixture *f) {
    const uint64_t start = HAP_perf_get_qtimer_count();
    for (size_t row = 0; row < ROWS; ++row) {
        for (size_t i = 0; i < WIDTH; ++i) {
            const size_t at = row * WIDTH + i;
            const double input = ((double)f->input[at] + f->in.offset) * f->in.scale;
            const double value = input / f->roots[row] * f->gamma[i] + f->bias[i];
            const double code = floor(value / f->out.scale - f->out.offset);
            f->split[at] = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
        }
    }
    return HAP_perf_get_qtimer_count() - start;
}

static uint64_t guarded_output(struct fixture *f, size_t *fallbacks) {
    const uint64_t start = HAP_perf_get_qtimer_count();
    size_t count = 0;
    const double inv_scale = 1.0 / f->out.scale;
    for (size_t row = 0; row < ROWS; ++row) {
        const double inv_root = 1.0 / f->roots[row];
        for (size_t i = 0; i < WIDTH; ++i) {
            const size_t at = row * WIDTH + i;
            int fallback;
            f->guarded[at] = rms_guarded_code(f->input[at], f->in, f->out, f->roots[row],
                                              inv_root, inv_scale, f->gamma[i], f->bias[i], &fallback);
            count += (size_t)fallback;
        }
    }
    *fallbacks = count;
    return HAP_perf_get_qtimer_count() - start;
}

static size_t differences(const uint16_t *a, const uint16_t *b, size_t *first) {
    size_t count = 0;
    *first = COUNT;
    for (size_t i = 0; i < COUNT; ++i) {
        if (a[i] != b[i]) {
            if (!count) *first = i;
            ++count;
        }
    }
    return count;
}

#ifdef RMS_FALLBACK_DIAGNOSTIC
static void diagnose_fallback(struct fixture *f, FILE *report, size_t op) {
    uint32_t *indices = malloc(COUNT * sizeof *indices);
    CHECK(indices);
    size_t count = 0, interior = 0, outside = 0, required = 0, unguarded_bad = 0;
    const double inv_scale = 1.0 / f->out.scale;
    for (size_t row = 0; row < ROWS; ++row) {
        const double inv_root = 1.0 / f->roots[row];
        for (size_t i = 0; i < WIDTH; ++i) {
            const size_t at = row * WIDTH + i;
            int fallback;
            const uint16_t guarded = rms_guarded_code(f->input[at], f->in, f->out,
                f->roots[row], inv_root, inv_scale, f->gamma[i], f->bias[i], &fallback);
            const double input = ((double)f->input[at] + f->in.offset) * f->in.scale;
            const double estimate = ((input * inv_root) * f->gamma[i] + f->bias[i]) *
                                    inv_scale - f->out.offset;
            CHECK(isfinite(estimate));
            const double code = floor(estimate);
            const uint16_t unguarded = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
            CHECK(guarded == f->control[at]);
            unguarded_bad += (size_t)(unguarded != f->control[at]);
            if (fallback) {
                indices[count++] = (uint32_t)at;
                interior += (size_t)(estimate >= 0 && estimate < 65535);
                outside += (size_t)(estimate < 0 || estimate >= 65535);
                required += (size_t)(unguarded != f->control[at]);
            }
        }
    }
    CHECK(interior + outside == count && required == unguarded_bad);
    CHECK(fprintf(report, "fallback_audit op=rms%zu codes=%u fallback=%zu interior=%zu outside=%zu "
                  "required=%zu unguarded_mismatch=%zu\n", op + 1, COUNT, count, interior,
                  outside, required, unguarded_bad) > 0);
    for (unsigned rep = 0; rep < 6; ++rep) {
        const uint64_t start = HAP_perf_get_qtimer_count();
        for (size_t j = 0; j < count; ++j) {
            const size_t at = indices[j], row = at / WIDTH, i = at % WIDTH;
            const double input = ((double)f->input[at] + f->in.offset) * f->in.scale;
            const double value = input / f->roots[row] * f->gamma[i] + f->bias[i];
            const double code = floor(value / f->out.scale - f->out.offset);
            f->split[at] = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
        }
        const uint64_t elapsed = HAP_perf_get_qtimer_count() - start;
        for (size_t j = 0; j < count; ++j)
            CHECK(f->split[indices[j]] == f->control[indices[j]]);
        CHECK(fprintf(report, "fallback_replay op=rms%zu rep=%u count=%zu ticks=%llu\n",
                      op + 1, rep, count, (unsigned long long)elapsed) > 0);
    }
    free(indices);
}
#endif

static void check_rounding_boundary(FILE *report) {
    const uint16_t input_code = 68;
    const struct fixed_encoding in = {0.026809655129909515, -3848};
    const struct fixed_encoding out = {0.000702570891007781, -26969};
    const double epsilon = 9.999999974752427e-7;
    const double gamma = -16.551867622058229;
    uint16_t codes[WIDTH], exact[WIDTH];
    double gammas[WIDTH], biases[WIDTH];
    for (size_t i = 0; i < WIDTH; ++i) {
        codes[i] = input_code;
        gammas[i] = gamma;
        biases[i] = 0;
    }
    CHECK(!fixed_rmsnorm(codes, in, gammas, biases, WIDTH, epsilon, out, exact));
    const double input = ((double)input_code + in.offset) * in.scale;
    double sum = 0;
    for (size_t i = 0; i < WIDTH; ++i) sum += input * input;
    const double root = sqrt(sum / (double)WIDTH + epsilon);
    const double value = input * (1.0 / root) * gamma;
    const double code = floor(value * (1.0 / out.scale) - out.offset);
    const uint16_t reciprocal = (uint16_t)(code < 0 ? 0 : code > 65535 ? 65535 : code);
    CHECK(reciprocal != exact[0]);
    CHECK(rms_guard_parameters(in, out, gammas, biases, WIDTH));
    int fallback;
    const uint16_t guarded = rms_guarded_code(input_code, in, out, root, 1.0 / root,
                                               1.0 / out.scale, gamma, 0, &fallback);
    CHECK(fallback && guarded == exact[0]);
#ifdef RMS_HVX_PROBE
    float gamma_f[WIDTH], bias_f[WIDTH];
    uint16_t hvx[WIDTH];
    for (size_t i = 0; i < WIDTH; ++i) {
        gamma_f[i] = (float)gammas[i];
        bias_f[i] = (float)(biases[i] / out.scale - out.offset);
    }
    const size_t hvx_fallback = rms_hvx_output(codes, 1, WIDTH, in, out, gammas, biases, &root,
                                                gamma_f, bias_f, hvx);
    for (size_t i = 0; i < WIDTH; ++i) CHECK(hvx[i] == exact[i]);
    CHECK(hvx_fallback > 0);
    CHECK(fprintf(report, "hvx_boundary codes=%u fallback=%zu mismatch=0\n",
                  (unsigned)WIDTH, hvx_fallback) > 0);
#endif
    CHECK(fprintf(report, "boundary n=%u input=%u exact=%u reciprocal=%u guarded=%u fallback=%d\n",
                  (unsigned)WIDTH, (unsigned)input_code, (unsigned)exact[0], (unsigned)reciprocal,
                  (unsigned)guarded, fallback) > 0);
}

int main(int argc, char **argv) {
    CHECK(argc == 3);
    FILE *report = fopen(argv[1], "w");
    CHECK(report);
    char path[1024];
    size_t bytes;
    path_join(path, sizeof path, argv[2], "fixed_t512.bin");
    const uint8_t *profile = read_file(path, 0, &bytes);
    path_join(path, sizeof path, argv[2], "hidden_short.f32");
    const float *hidden = read_file(path, COUNT * sizeof(float), NULL);
    struct fixture *f = calloc(2, sizeof *f);
    CHECK(f);
    prepare(&f[0], profile, bytes, "hidden_in", "rms1", "rms1_gamma", "rms1_bias_reshape");
    prepare(&f[1], profile, bytes, "residual1", "rms2", "rms2_gamma", "rms2_bias_reshape");
    for (size_t op = 0; op < 2; ++op) {
        f[op].control = malloc(COUNT * sizeof(uint16_t));
        f[op].split = malloc(COUNT * sizeof(uint16_t));
        f[op].guarded = malloc(COUNT * sizeof(uint16_t));
        CHECK(f[op].control && f[op].split && f[op].guarded);
#ifdef RMS_HVX_PROBE
        f[op].hvx = malloc(COUNT * sizeof(uint16_t));
        CHECK(f[op].hvx);
#endif
        CHECK(rms_guard_parameters(f[op].in, f[op].out, f[op].gamma, f[op].bias, WIDTH));
        path_join(path, sizeof path, argv[2], op ? "prefill.rms2.u16" : "prefill.rms1.u16");
        f[op].expected = read_file(path, COUNT * sizeof(uint16_t), NULL);
        if (op) {
            path_join(path, sizeof path, argv[2], "prefill.residual1.u16");
            f[op].input = read_file(path, COUNT * sizeof(uint16_t), NULL);
        } else {
            f[op].input = malloc(COUNT * sizeof(uint16_t));
            CHECK(f[op].input);
            CHECK(!fixed_prefill_encode_rows(hidden, ROWS, WIDTH, f[op].in, f[op].input));
        }
    }
    check_rounding_boundary(report);
#ifdef RMS_HVX_PROBE
    for (size_t op = 0; op < 2; ++op) {
        control(&f[op]);
        reduce(&f[op]);
        const size_t count = rms_hvx_output(f[op].input, ROWS, WIDTH, f[op].in, f[op].out,
            f[op].gamma, f[op].bias, f[op].roots, f[op].gamma_f, f[op].bias_f, f[op].hvx);
        size_t first;
        const size_t bad = differences(f[op].hvx, f[op].control, &first);
        CHECK(fprintf(report, "hvx_check op=rms%zu codes=%u fallback=%zu mismatch=%zu first=%zu\n",
                      op + 1, COUNT, count, bad, first) > 0);
        CHECK(!fflush(report));
        CHECK(!bad);
    }
#endif
    for (unsigned rep = 0; rep < 6; ++rep) {
        for (size_t op = 0; op < 2; ++op) {
            uint64_t original, reduction, output, guarded;
            size_t fallbacks;
#ifdef RMS_HVX_PROBE
            uint64_t hvx_ticks;
            size_t hvx_fallback;
#endif
            if (!(rep & 1)) original = control(&f[op]);
            reduction = reduce(&f[op]);
            if (rep & 1) {
#ifdef RMS_HVX_PROBE
                const uint64_t start = HAP_perf_get_qtimer_count();
                hvx_fallback = rms_hvx_output(f[op].input, ROWS, WIDTH, f[op].in, f[op].out,
                    f[op].gamma, f[op].bias, f[op].roots, f[op].gamma_f, f[op].bias_f, f[op].hvx);
                hvx_ticks = HAP_perf_get_qtimer_count() - start;
#endif
                guarded = guarded_output(&f[op], &fallbacks);
                output = original_output(&f[op]);
            } else {
                output = original_output(&f[op]);
                guarded = guarded_output(&f[op], &fallbacks);
#ifdef RMS_HVX_PROBE
                const uint64_t start = HAP_perf_get_qtimer_count();
                hvx_fallback = rms_hvx_output(f[op].input, ROWS, WIDTH, f[op].in, f[op].out,
                    f[op].gamma, f[op].bias, f[op].roots, f[op].gamma_f, f[op].bias_f, f[op].hvx);
                hvx_ticks = HAP_perf_get_qtimer_count() - start;
#endif
            }
            if (rep & 1) original = control(&f[op]);
            size_t first, ignored;
            CHECK(!differences(f[op].control, f[op].expected, &ignored));
            CHECK(!differences(f[op].split, f[op].expected, &ignored));
            const size_t bad = differences(f[op].guarded, f[op].expected, &first);
            CHECK(fprintf(report, "rep=%u op=rms%zu codes=%u control=%llu reduce=%llu output=%llu guarded=%llu fallback=%zu mismatch=%zu first=%zu\n",
                          rep, op + 1, COUNT, (unsigned long long)original, (unsigned long long)reduction,
                          (unsigned long long)output, (unsigned long long)guarded, fallbacks, bad, first) > 0);
            CHECK(!bad);
#ifdef RMS_HVX_PROBE
            const size_t hvx_bad = differences(f[op].hvx, f[op].expected, &first);
            CHECK(fprintf(report, "hvx rep=%u op=rms%zu ticks=%llu fallback=%zu mismatch=%zu first=%zu\n",
                          rep, op + 1, (unsigned long long)hvx_ticks, hvx_fallback, hvx_bad, first) > 0);
            CHECK(!hvx_bad);
#endif
        }
        CHECK(!fflush(report));
    }
#ifdef RMS_FALLBACK_DIAGNOSTIC
    for (size_t op = 0; op < 2; ++op) diagnose_fallback(&f[op], report, op);
#endif
    CHECK(fprintf(report, "RMS_PROBE status=0\n") > 0);
    for (size_t op = 0; op < 2; ++op) {
#ifdef RMS_HVX_PROBE
        free(f[op].hvx);
#endif
        free(f[op].guarded); free(f[op].split); free(f[op].control);
        free(f[op].expected); free(f[op].input);
    }
    free(f); free((void *)hidden); free((void *)profile);
    return fclose(report) ? 1 : 0;
}
