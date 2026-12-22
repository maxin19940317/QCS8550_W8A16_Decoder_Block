#include "fixed_kernels.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed: %s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

enum { COUNT = 32768 };
static float input[COUNT] __attribute__((aligned(128)));
static uint16_t expected[COUNT] __attribute__((aligned(128)));
static uint16_t actual[COUNT] __attribute__((aligned(128)));
static uint32_t state = 0x8550u;

static uint32_t next_random(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static int compare(size_t count, size_t *low, size_t *high) {
    CHECK(fixed_encode_host_input(input, count, (struct fixed_encoding){0.03349481150507927, -3852}, expected) == 0);
    CHECK(fixed_encode_host_input_hvx(input, count, (struct fixed_encoding){0.03349481150507927, -3852}, actual) == 0);
    for (size_t i = 0; i < count; ++i) {
        *low += expected[i] == 0;
        *high += expected[i] == 65535;
        if (expected[i] != actual[i]) {
            fprintf(stderr, "input mismatch i=%zu input=%.9g expected=%u actual=%u\n",
                    i, (double)input[i], expected[i], actual[i]);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    const struct fixed_encoding out = {0.03349481150507927, -3852};
    const float low = (float)(out.offset * out.scale);
    const double high = ((int64_t)65535 + out.offset) * out.scale;
    const float span = (float)high - low;
    size_t low_count = 0, high_count = 0;
    for (size_t i = 0; i < COUNT; ++i) {
        const int target = (int)(next_random() % 68000) - 1000;
        double code = target;
        if (i % 5 == 0) code += 0.5;
        else if (i % 5 == 1) code = nextafter(code + 0.5, -INFINITY);
        else if (i % 5 == 2) code = nextafter(code + 0.5, INFINITY);
        input[i] = (float)((double)low + code * (double)span / 65535.0);
    }
    CHECK(compare(COUNT, &low_count, &high_count) == 0);
    for (size_t i = 0; i < COUNT; ++i) {
        const uint32_t r = next_random();
        const double unit = (double)(r >> 8) / 16777216.0;
        input[i] = (float)((double)low - (double)span + 3.0 * unit * (double)span);
    }
    CHECK(compare(COUNT, &low_count, &high_count) == 0);
    CHECK(low_count > 0 && high_count > 0);

    input[0] = 0x1p-149f;
    input[1] = -0x1p-149f;
    input[2] = FLT_MIN;
    CHECK(compare(COUNT, &low_count, &high_count) == 0);

    const float saved = input[0];
    uint16_t before = actual[0];
    input[0] = NAN;
    CHECK(fixed_encode_host_input_hvx(input, COUNT, out, actual) != 0);
    CHECK(actual[0] == before);
    input[0] = saved;
    printf("FIXED_INPUT_DYNAMIC_GUARD_UNIT PASS codes=%d low=%zu high=%zu\n",
           3 * COUNT, low_count, high_count);
    return 0;
}
