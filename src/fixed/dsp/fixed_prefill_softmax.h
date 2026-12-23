#ifndef DECODER_BLOCK_FIXED_PREFILL_SOFTMAX_H
#define DECODER_BLOCK_FIXED_PREFILL_SOFTMAX_H

#include <stddef.h>
#include <stdint.h>

// T512 candidate: Q15 exponent table and U16 probability encoding (scale 1/65536, offset zero).
// The table includes the first zero, if representable by a uint16 delta. Returns zero on failure.
size_t fixed_prefill_exp_table(double scale, uint16_t *table, size_t capacity);

// The caller supplies the visible prefix only. The output may alias scores.
// allow_hvx selects the same integer normalization in groups of 64 aligned output codes.
int fixed_prefill_softmax(const uint16_t *scores, size_t visible, const uint16_t *table,
                          size_t entries, int allow_hvx, uint16_t *probability);

// Dense [14 heads][rows queries][512 codes]. rows may cover one complete 64-row T512 tile.
// Each row consumes only first + row + 1 scores and writes zero to every invisible probability.
int fixed_prefill_softmax_tile(const uint16_t *scores, size_t rows, size_t first,
                               const uint16_t *table, size_t entries, int allow_hvx,
                               uint16_t *probability);

#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
enum { FIXED_AV_PANEL_ROWS = 64, FIXED_AV_PANEL_COLS = 32 };
// For a tile ending at width=first+64: [head][lo/hi][column/32][row][column%32].
struct fixed_av_panel {
    uint8_t *bytes;
    uint32_t *sums;
    size_t first;
#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_NATIVE_QF32
    float exp_scale_log2e;
#endif
};

static inline size_t fixed_av_panel_row_offset(size_t row, size_t col) {
    return (col / FIXED_AV_PANEL_COLS * FIXED_AV_PANEL_ROWS + row) * FIXED_AV_PANEL_COLS;
}

void fixed_prefill_av_pack_row(const uint16_t *probability, size_t head, size_t row,
                               const struct fixed_av_panel *panel);
#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_OPT
int fixed_prefill_softmax_av_pack(const uint16_t *scores, size_t visible, const uint16_t *table,
                                  size_t entries, int allow_hvx, size_t head, size_t row,
                                  const struct fixed_av_panel *panel, uint16_t *scratch_row);
#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_NATIVE_QF32
int fixed_prefill_softmax_av_pack_4rows(const uint16_t *scores4, const uint16_t *table,
                                        size_t entries, int allow_hvx, size_t head, size_t row0,
                                        const struct fixed_av_panel *panel, uint16_t *scratch4);
#endif
#endif
#endif

#endif
