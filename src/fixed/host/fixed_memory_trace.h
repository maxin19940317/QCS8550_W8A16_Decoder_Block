#ifndef QCS_FIXED_MEMORY_TRACE_H
#define QCS_FIXED_MEMORY_TRACE_H
#include "decoder_block.h"
#include <inttypes.h>
#include <stdio.h>

static int fixed_write_memory_trace(FILE *file, unsigned rep, const struct decoder_fixed_memory_trace *trace) {
    static const char *names[] = {"qk", "score", "softmax", "av"};
    uint64_t previous = 0;
    if (!file || !trace) return -1;
    for (unsigned tile = 0; tile < DECODER_FIXED_MEMORY_TILES; ++tile) {
        const struct decoder_fixed_memory_tile *t = &trace->tile[tile];
        for (unsigned stage = 0; stage < DECODER_FIXED_MEMORY_STAGES; ++stage) {
#ifdef DECODER_BLOCK_FIXED_T512_QK_SCORE_FUSE
            const int allow_empty = stage == DECODER_FIXED_MEMORY_SCORE;
#else
            const int allow_empty = 0;
#endif
            if (!t->start[stage] || t->start[stage] < previous ||
                (allow_empty ? t->end[stage] < t->start[stage] : t->end[stage] <= t->start[stage])) return -1;
            previous = t->end[stage];
        }
        for (unsigned kind = 0; kind < 2; ++kind)
            if (!t->activation[kind] || !t->weights[kind] || !t->readback[kind]) return -1;
    }
    for (unsigned tile = 0; tile < DECODER_FIXED_MEMORY_TILES; ++tile) {
        const struct decoder_fixed_memory_tile *t = &trace->tile[tile];
        for (unsigned stage = 0; stage < DECODER_FIXED_MEMORY_STAGES; ++stage) {
            const int kind = stage == DECODER_FIXED_MEMORY_QK ? 0 : stage == DECODER_FIXED_MEMORY_AV ? 1 : -1;
            const uint64_t activation = kind < 0 ? 0 : t->activation[kind];
            const uint64_t weights = kind < 0 ? 0 : t->weights[kind];
            const uint64_t readback = kind < 0 ? 0 : t->readback[kind];
            if (fprintf(file, "%u\t%u\t%s\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\n",
                        rep, tile, names[stage], t->start[stage], t->end[stage],
                        activation, weights, readback) < 0) return -1;
        }
    }
    return fflush(file) ? -1 : 0;
}
#endif
