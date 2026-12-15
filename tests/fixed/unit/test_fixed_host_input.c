#include "fixed_kernels.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static float from_bits(uint32_t bits) {
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

int main(void) {
    const struct fixed_encoding encoding = {0.00029504127451218665, -30059};
    const float input[] = {from_bits(UINT32_C(0x3ec121ac)), from_bits(UINT32_C(0xbf18755f))};
    uint16_t output[] = {0x5a5a, 0x5a5a};
    CHECK(fixed_encode_host_input(input, 2, encoding, output) == 0);
#ifdef FIXED_HOST_INPUT_MUTATION
    CHECK(output[0] == 31337 && output[1] == 28040);
    puts("FIXED_HOST_INPUT_MUTATION PASS");
#else
    CHECK(output[0] == 31338 && output[1] == 28041);
    uint16_t sentinel[] = {0x5a5a, 0x5a5a};
    CHECK(fixed_encode_host_input(NULL, 2, encoding, sentinel) != 0);
    CHECK(sentinel[0] == 0x5a5a && sentinel[1] == 0x5a5a);
    CHECK(fixed_encode_host_input(input, 0, encoding, sentinel) != 0);
    CHECK(sentinel[0] == 0x5a5a && sentinel[1] == 0x5a5a);
    puts("FIXED_HOST_INPUT_EXACT PASS");
#endif
    return 0;
}
