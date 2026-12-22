#define RMS_FALLBACK_DIAGNOSTIC
#define main rms_probe_main
#include "probe.c"
#undef main

int main(void) {
    struct fixture *f = calloc(1, sizeof *f);
    CHECK(f);
    f->input = malloc(COUNT * sizeof *f->input);
    f->control = malloc(COUNT * sizeof *f->control);
    f->split = malloc(COUNT * sizeof *f->split);
    CHECK(f->input && f->control && f->split);
    f->in = (struct fixed_encoding){0.026809655129909515, -3848};
    f->out = (struct fixed_encoding){0.000702570891007781, -26969};
    f->epsilon = 9.999999974752427e-7;
    for (size_t i = 0; i < WIDTH; ++i) {
        f->gamma[i] = -16.551867622058229;
        f->bias[i] = 0;
    }
    for (size_t at = 0; at < COUNT; ++at) f->input[at] = 68;
    double sum = 0;
    const double input = ((double)68 + f->in.offset) * f->in.scale;
    for (size_t i = 0; i < WIDTH; ++i) sum += input * input;
    for (size_t row = 0; row < ROWS; ++row) {
        f->roots[row] = sqrt(sum / WIDTH + f->epsilon);
        CHECK(!fixed_rmsnorm(f->input + row * WIDTH, f->in, f->gamma, f->bias,
                             WIDTH, f->epsilon, f->out, f->control + row * WIDTH));
    }
    FILE *report = tmpfile();
    CHECK(report);
    diagnose_fallback(f, report, 0);
    rewind(report);
    unsigned codes;
    size_t fallback, interior, outside, required, mismatch;
    CHECK(fscanf(report, "fallback_audit op=rms1 codes=%u fallback=%zu interior=%zu outside=%zu "
                 "required=%zu unguarded_mismatch=%zu", &codes, &fallback, &interior, &outside,
                 &required, &mismatch) == 6);
    CHECK(codes == COUNT && fallback == COUNT && interior == COUNT && outside == 0 &&
          required == COUNT && mismatch == COUNT);
    CHECK(!fclose(report));
    free(f->split);
    free(f->control);
    free(f->input);
    free(f);
    puts("RMS_FALLBACK_DIAGNOSTIC PASS");
    return 0;
}
