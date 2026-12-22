#include "fixed_memory_trace.h"
#include <assert.h>
#include <string.h>

int main(void) {
    struct decoder_fixed_memory_trace trace;
    memset(&trace, 0, sizeof(trace));
    uint64_t tick = 100;
    for (unsigned tile = 0; tile < DECODER_FIXED_MEMORY_TILES; ++tile) {
        for (unsigned stage = 0; stage < DECODER_FIXED_MEMORY_STAGES; ++stage) {
            trace.tile[tile].start[stage] = tick++;
            trace.tile[tile].end[stage] = tick++;
        }
        for (unsigned kind = 0; kind < 2; ++kind) {
            trace.tile[tile].activation[kind] = 1;
            trace.tile[tile].weights[kind] = 2;
            trace.tile[tile].readback[kind] = 3;
        }
    }
    FILE *f = tmpfile();
    assert(f && fixed_write_memory_trace(f, 2, &trace) == 0);
    rewind(f);
    char line[256];
    assert(fgets(line, sizeof(line), f));
    assert(!strcmp(line, "2\t0\tqk\t100\t101\t1\t2\t3\n"));
    unsigned lines = 1;
    while (fgets(line, sizeof(line), f)) ++lines;
    assert(lines == 32);
    trace.tile[1].start[0] = trace.tile[0].end[3] - 1;
    assert(fixed_write_memory_trace(f, 3, &trace) == -1);
    fclose(f);
    return 0;
}
