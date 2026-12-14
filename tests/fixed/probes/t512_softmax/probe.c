#include "decoder_block.h"
#include "fixed_prefill_softmax.h"
#include "fixed_project.h"
#include <HAP_perf.h>
#include <HAP_power.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ROWS = DECODER_BLOCK_BATCH, HEADS = DECODER_BLOCK_HIDDEN / DECODER_BLOCK_HEAD,
       PARTS = DECODER_BLOCK_FIXED_WORKERS, JOBS = ROWS * HEADS, CODES = JOBS * ROWS, REPS = 5 };

static int vote_turbo(void *client) {
    HAP_power_request_t r = {0};
    r.type = HAP_power_set_apptype;
    r.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if (HAP_power_set(client, &r)) return -1;
    memset(&r, 0, sizeof(r));
    r.type = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable = 1;
    r.dcvs_v3.set_core_params = r.dcvs_v3.set_bus_params = 1;
    r.dcvs_v3.core_params.min_corner = r.dcvs_v3.core_params.max_corner =
        r.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO;
    r.dcvs_v3.bus_params.min_corner = r.dcvs_v3.bus_params.max_corner =
        r.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO;
    return HAP_power_set(client, &r);
}

static unsigned compare(const uint16_t *score, const uint16_t *got, const uint16_t *expected,
                        unsigned *max_code, FILE *report) {
    unsigned different = 0;
    *max_code = 0;
    for (size_t job = 0; job < JOBS; ++job)
        for (size_t k = 0; k <= job % ROWS; ++k) {
            const size_t at = job * ROWS + k;
            const unsigned error = (unsigned)abs((int)got[at] - expected[at]);
            if (error) {
                if (different == 0)
                    fprintf(report, "first_difference job=%zu key=%zu score=%u got=%u expected=%u\n",
                            job, k, score[at], got[at], expected[at]);
                ++different;
                if (error > *max_code) *max_code = error;
            }
        }
    return different;
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    FILE *report = fopen(argv[1], "w");
    FILE *input = fopen(argv[2], "rb");
    struct fixed_projector *pool = NULL;
    uint16_t *score = NULL, *expected = NULL, *probability = NULL, *table = NULL;
    unsigned power_client = 0;
    int rc = 1;
    uint32_t header[4];
    if (!report || !input || fread(header, sizeof(*header), 4, input) != 4 ||
        memcmp(header, "Q3SM", 4) || header[1] < 2 || header[1] > 32768 ||
        header[2] != HEADS || header[3] != ROWS) goto done;

    const size_t entries = header[1];
    const size_t table_bytes = (size_t)65536 * sizeof(uint16_t);
    if (vote_turbo(&power_client)) goto done;
    table = memalign(128, table_bytes);
    score = memalign(128, CODES * sizeof(*score));
    expected = memalign(128, CODES * sizeof(*expected));
    probability = memalign(128, CODES * sizeof(*probability));
    if (!table) goto done;
    memset(table, 0, table_bytes);
    if (!score || !expected || !probability || fread(table, 2, entries, input) != entries ||
        fread(score, 2, CODES, input) != CODES || fread(expected, 2, CODES, input) != CODES ||
        fgetc(input) != EOF || fixed_projector_create(&pool)) goto done;
    fprintf(report, "table entries=%zu first=%u last=%u\n", entries, table[0], table[entries - 1]);

    rc = 0;
    for (unsigned rep = 0; rep <= REPS && !rc; ++rep) {
        for (unsigned i = 0; i < 2 && !rc; ++i) {
            const unsigned hvx = (rep + i) % 2;
            const uint64_t start = HAP_perf_get_qtimer_count();
            rc = fixed_pool_prefill_softmax(pool, score, table, 65536, hvx, probability);
            const uint64_t elapsed = HAP_perf_get_qtimer_count() - start;
            unsigned max_code;
            const unsigned different = compare(score, probability, expected, &max_code, report);
            fprintf(report, "%s rep=%u ticks=%llu different=%u max_code=%u\n",
                    hvx ? "hvx" : "scalar", rep, (unsigned long long)elapsed, different, max_code);
            fflush(report);
            if (different) rc = 1;
            if (!rc && hvx && rep == REPS) {
                FILE *codes = fopen(argv[3], "wb");
                if (!codes) rc = 1;
                else {
                    for (size_t row = 0; row < JOBS && !rc; ++row) {
                        const size_t visible = row % ROWS + 1;
                        rc = fwrite(probability + row * ROWS, sizeof(*probability), visible, codes) != visible;
                    }
                    if (fclose(codes)) rc = 1;
                }
            }
        }
    }
done:
    if (report) fprintf(report, "FIXED_T512_SOFTMAX status=%d\n", rc);
    fixed_projector_destroy(pool);
    free(probability);
    free(table);
    free(expected);
    free(score);
    if (input) fclose(input);
    if (report) fclose(report);
    return rc;
}
