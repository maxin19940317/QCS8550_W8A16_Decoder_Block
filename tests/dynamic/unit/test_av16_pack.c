#include "linear_hmx.c"
#include <stdio.h>

static struct decoder_qk16 state;
static uint8_t vtcm[HI_AT + 2 * ACT_TILE] __attribute__((aligned(128)));
static float query[64][DECODER_BLOCK_HIDDEN] __attribute__((aligned(128)));

int main(void) {
    int failed = 0;
    for (int r = 0; r < ROWS; ++r)
        for (int d = 0; d < QK_HEAD; ++d)
            query[r][d] = (float)((r * 31 + d * 17) % 211 - 105) * 0.013f;
    if (qk16_queries(&state, vtcm, query[0])) return 1;
    for (int r = 0; r < ROWS; ++r) {
        int32_t sum = 0;
        for (int d = 0; d < QK_HEAD; ++d) {
            const uint16_t code = (uint16_t)state.aq[r][d];
            const size_t index = (size_t)(r / 4) * 4 * TILE + (r % 4) * TILE +
                                 (d / TILE) * ACT_TILE + d % TILE;
            sum += state.aq[r][d] + 32768;
            if (vtcm[LO_AT + index] != (code & 255) ||
                vtcm[HI_AT + index] != ((code >> 8) ^ 128)) ++failed;
        }
        if (state.qoffset[r] != 128 * sum) ++failed;
    }
    const uint16_t choices[] = {0, 1, 255, 256, 32767, 32768, 65534, 65535};
    for (int r = 0; r < ROWS; ++r)
        for (int p = 0; p < QK_KEYS; ++p)
            state.p16[0][r][p] = choices[(r + p) % 8];
    for (unsigned first = 0; first <= 448; first += 448)
        for (unsigned panel = 0; panel < (first + ROWS) / TILE; ++panel) {
            if (av16_probability(&state, vtcm, 0, first, panel)) return 1;
            for (unsigned r = 0; r < ROWS; ++r) {
                int32_t sum = 0;
                const int visible = panel * TILE + TILE <= first + r + 1;
                for (int p = 0; p < TILE; ++p) {
                    const uint16_t code = visible ? state.p16[0][r][panel * TILE + p] : 0;
                    const size_t index = (size_t)r * TILE + p;
                    sum += code;
                    if (vtcm[LO_AT + index] != (code & 255) ||
                        vtcm[HI_AT + index] != (code >> 8)) ++failed;
                }
                if (state.qoffset[r] != 128 * sum) ++failed;
            }
        }
    printf("av16_pack failed=%d\n", failed);
    return failed != 0;
}
