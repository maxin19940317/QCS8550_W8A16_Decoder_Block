#include "../../../../src/fixed/dsp/fixed_prefill_hmx.c"
#include "fixed_prefill_kernels.h"
#include <HAP_perf.h>
#include <stdio.h>

#ifdef FIXED_PREFILL_FULL_PROJECT_SOA_HVX
#if !defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) || defined(DECODER_BLOCK_FIXED_T512_PROJ_DIRECT)
#error "SoA probe requires INT32 blocks without direct projection"
#endif
#include "fixed_prefill_soa.h"
#endif

#if defined(FIXED_PREFILL_FULL_PROJECT_BLOCKS_STATS) && \
    (!defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32) || !defined(DECODER_BLOCK_FIXED_T512_PROJ_INTEGER))
#error "projection block statistics require the INT32 integer projection path"
#endif

enum { TOTAL_ROWS = 512, REPEATS = 5 };
static const char *const names[FIXED_PREFILL_OPS] = {"q", "k", "v", "o", "gate", "up", "down"};

struct op_meta {
    uint32_t width, outputs;
    double input_scale;
    int32_t input_offset;
    uint32_t reserved0;
    double output_scale;
    int32_t output_offset;
    uint32_t reserved1;
};

struct meta {
    char magic[4];
    uint32_t version, ops, rows, reserved, alignment_pad;
    struct op_meta op[FIXED_PREFILL_OPS];
};

struct timings {
    uint64_t requant, production, direct, clock_pairs;
};

#ifdef FIXED_PREFILL_FULL_PROJECT_DETAIL
struct detail_timings {
    uint64_t pack, weight, clear, hmx, readback, merge;
};

#ifndef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
static int detail_project(struct fixed_prefill_hmx *h, int op, const uint16_t *input,
                          size_t rows, const int64_t **sums, struct detail_timings *t) {
    const int width = h->op[op].width, outputs = h->op[op].outputs;
    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    uint64_t mark = HAP_perf_get_qtimer_count();
    load_activation(h->vtcm, input, width, rows);
    t->pack += HAP_perf_get_qtimer_count() - mark;
    for (int tile = 0; tile < outputs / TILE; ++tile) {
        const uint8_t *weights = h->op[op].tiles + (size_t)tile * chunk;
        mark = HAP_perf_get_qtimer_count();
        for (size_t i = 0; i < chunk / sizeof(HVX_Vector); ++i)
            ((HVX_Vector *)(h->vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
        t->weight += HAP_perf_get_qtimer_count() - mark;
        for (int plane = 0; plane < 2; ++plane) {
            const int offset = plane ? HI_AT : LO_AT;
            mark = HAP_perf_get_qtimer_count();
            hexkl_micro_hmx_acc_clear_int32();
            t->clear += HAP_perf_get_qtimer_count() - mark;
            mark = HAP_perf_get_qtimer_count();
            for (int k = 0; k < width / TILE; ++k)
                if (hexkl_micro_hmx_mm_u8i8(h->vtcm, offset + k * ACT_TILE,
                                            WEIGHT_AT + k * WEIGHT_TILE)) return -1;
            t->hmx += HAP_perf_get_qtimer_count() - mark;
            mark = HAP_perf_get_qtimer_count();
            if (hexkl_micro_hmx_acc_read_int32(h->vtcm, CONFIG_AT,
                                               RESULT_AT + plane * RESULT_BYTES)) return -1;
            t->readback += HAP_perf_get_qtimer_count() - mark;
        }
        mark = HAP_perf_get_qtimer_count();
        for (size_t row = 0; row < rows; ++row)
            merge_row((const HVX_Vector *)(h->vtcm + RESULT_AT) + row,
                      (const HVX_Vector *)(h->vtcm + RESULT_AT + RESULT_BYTES) + row,
                      h->sum + row * outputs + tile * TILE);
        t->merge += HAP_perf_get_qtimer_count() - mark;
    }
    *sums = h->sum;
    return 0;
}
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
static int detail_project_blocks(struct fixed_prefill_hmx *h, int op, const uint16_t *input,
                                 size_t rows, const int32_t **blocks,
                                 struct detail_timings *t) {
    const int width = h->op[op].width, outputs = h->op[op].outputs;
    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    uint64_t mark = HAP_perf_get_qtimer_count();
    load_activation(h->vtcm, input, width, rows);
    t->pack += HAP_perf_get_qtimer_count() - mark;
    int32_t *target = (int32_t *)h->sum;
    for (int tile = 0; tile < outputs / TILE; ++tile) {
        const uint8_t *weights = h->op[op].tiles + (size_t)tile * chunk;
        mark = HAP_perf_get_qtimer_count();
        for (size_t i = 0; i < chunk / sizeof(HVX_Vector); ++i)
            ((HVX_Vector *)(h->vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
        t->weight += HAP_perf_get_qtimer_count() - mark;
        for (int plane = 0; plane < 2; ++plane) {
            const int offset = plane ? HI_AT : LO_AT;
            mark = HAP_perf_get_qtimer_count();
            hexkl_micro_hmx_acc_clear_int32();
            t->clear += HAP_perf_get_qtimer_count() - mark;
            mark = HAP_perf_get_qtimer_count();
            for (int k = 0; k < width / TILE; ++k)
                if (hexkl_micro_hmx_mm_u8i8(h->vtcm, offset + k * ACT_TILE,
                                            WEIGHT_AT + k * WEIGHT_TILE)) return -1;
            t->hmx += HAP_perf_get_qtimer_count() - mark;
            mark = HAP_perf_get_qtimer_count();
            if (hexkl_micro_hmx_acc_read_int32(h->vtcm, CONFIG_AT,
                                               RESULT_AT + plane * RESULT_BYTES)) return -1;
            t->readback += HAP_perf_get_qtimer_count() - mark;
        }
        mark = HAP_perf_get_qtimer_count();
        for (size_t row = 0; row < rows; ++row)
            merge_row_blocks((const HVX_Vector *)(h->vtcm + RESULT_AT) + row,
                             (const HVX_Vector *)(h->vtcm + RESULT_AT + RESULT_BYTES) + row,
                             target + row * outputs + tile * TILE);
        t->merge += HAP_perf_get_qtimer_count() - mark;
    }
    *blocks = target;
    return 0;
}
#endif
#endif

static int read_exact(const char *dir, const char *name, void *data, size_t size) {
    char path[1024];
    int length = snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (length <= 0 || (size_t)length >= sizeof(path)) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int rc = fread(data, 1, size, f) != size || fgetc(f) != EOF;
    if (fclose(f)) return -1;
    return rc ? -1 : 0;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *fixture = argv[1];
    FILE *report = fopen(argv[2], "a");
    if (!report) return 2;
    const char *failure_stage = "metadata";
    struct meta meta;
    int8_t *weights[FIXED_PREFILL_OPS] = {0};
    const int8_t *weight_ptrs[FIXED_PREFILL_OPS];
    float *scales[FIXED_PREFILL_OPS] = {0};
    uint16_t *input[FIXED_PREFILL_OPS] = {0}, *expected[FIXED_PREFILL_OPS] = {0}, *codes = NULL;
#ifdef FIXED_PREFILL_FULL_PROJECT_SOA_HVX
    struct project_soa soa[FIXED_PREFILL_OPS] = {{0}};
    int32_t *soa_memory[FIXED_PREFILL_OPS] = {0};
    uint16_t *soa_codes = NULL;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_CACHED
    struct fixed_prefill_project_channel *channels[FIXED_PREFILL_OPS] = {0};
#ifndef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
    uint16_t *stage = NULL;
#endif
#endif
    struct fixed_prefill_hmx *hmx = NULL;
    FILE *wf = NULL;
    int rc = 1, locked = 0;
    if (read_exact(fixture, "meta.bin", &meta, sizeof(meta)) ||
        memcmp(meta.magic, "FPF1", 4) || meta.version != 1 || meta.ops != FIXED_PREFILL_OPS ||
        meta.rows != TOTAL_ROWS || meta.reserved || meta.alignment_pad) goto done;
    failure_stage = "weights-and-inputs";
    char path[1024];
    int length = snprintf(path, sizeof(path), "%s/fixed_weights.bin", fixture);
    if (length <= 0 || (size_t)length >= sizeof(path) || !(wf = fopen(path, "rb"))) goto done;
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        if (meta.op[op].width != (uint32_t)required_widths[op] ||
            meta.op[op].outputs != (uint32_t)required_outputs[op] ||
            meta.op[op].reserved0 || meta.op[op].reserved1) goto done;
        const size_t weight_count = (size_t)required_widths[op] * required_outputs[op];
        const size_t input_bytes = (size_t)TOTAL_ROWS * required_widths[op] * sizeof(uint16_t);
        const size_t output_bytes = (size_t)TOTAL_ROWS * required_outputs[op] * sizeof(uint16_t);
        weights[op] = aligned_allocate(ALIGN, weight_count);
        scales[op] = aligned_allocate(ALIGN, (size_t)required_outputs[op] * sizeof(float));
        input[op] = aligned_allocate(ALIGN, input_bytes);
        expected[op] = aligned_allocate(ALIGN, output_bytes);
        if (!weights[op] || !scales[op] || !input[op] || !expected[op] ||
            fread(weights[op], 1, weight_count, wf) != weight_count ||
            fread(scales[op], sizeof(float), required_outputs[op], wf) != (size_t)required_outputs[op])
            goto done;
        char name[64];
        length = snprintf(name, sizeof(name), "%s.input.u16", names[op]);
        if (length <= 0 || (size_t)length >= sizeof(name) ||
            read_exact(fixture, name, input[op], input_bytes)) goto done;
        length = snprintf(name, sizeof(name), "%s.expected.u16", names[op]);
        if (length <= 0 || (size_t)length >= sizeof(name) ||
            read_exact(fixture, name, expected[op], output_bytes)) goto done;
        weight_ptrs[op] = weights[op];
    }
    const int trailing_weight_data = fgetc(wf) != EOF;
    const int weight_close_status = fclose(wf);
    wf = NULL;
    if (trailing_weight_data || weight_close_status) goto done;
    failure_stage = "buffers-and-hmx";
    codes = aligned_allocate(ALIGN, (size_t)FIXED_PREFILL_ROWS * MAX_OUTPUTS * sizeof(*codes));
#ifdef FIXED_PREFILL_FULL_PROJECT_SOA_HVX
    soa_codes = aligned_allocate(ALIGN, (size_t)FIXED_PREFILL_ROWS * MAX_OUTPUTS * sizeof(*soa_codes));
    if (!soa_codes) goto done;
#endif
    if (!codes ||
        fixed_prefill_hmx_create(weight_ptrs, required_widths, required_outputs, FIXED_PREFILL_OPS, &hmx) ||
        fixed_prefill_hmx_lock(hmx)) goto done;
    locked = 1;
    failure_stage = "projection";
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_CACHED
#ifndef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
    stage = aligned_allocate(ALIGN, (size_t)FIXED_PREFILL_ROWS * MAX_OUTPUTS * sizeof(*stage));
    if (!stage) goto done;
#endif
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        const struct fixed_encoding in = {meta.op[op].input_scale, meta.op[op].input_offset};
        const struct fixed_encoding out = {meta.op[op].output_scale, meta.op[op].output_offset};
        channels[op] = aligned_allocate(ALIGN, (size_t)required_outputs[op] * sizeof(*channels[op]));
        if (!channels[op] || fixed_prefill_project_prepare(hmx->op[op].row_sums, scales[op],
                                                            required_outputs[op], in, out, channels[op]))
            goto done;
#ifdef FIXED_PREFILL_FULL_PROJECT_SOA_HVX
        const size_t soa_count = (size_t)required_outputs[op] * 5;
        soa_memory[op] = aligned_allocate(ALIGN, soa_count * sizeof(*soa_memory[op]));
        if (!soa_memory[op] ||
            project_soa_prepare(channels[op], required_outputs[op], soa_memory[op],
                                soa_count, &soa[op])) goto done;
#endif
    }
#endif
    fprintf(report, "scope=seven full-shape projections, 512 rows, no client vote\n");
    for (int rep = 0; rep <= REPEATS; ++rep) {
        struct timings t = {0};
        size_t checked = 0;
#if defined(FIXED_PREFILL_PROJECT_STATS) && defined(FIXED_PREFILL_FULL_PROJECT_SOA_HVX)
        struct project_requant_stats soa_totals = {0};
#endif
#ifdef FIXED_PREFILL_PROJECT_STATS
        fixed_prefill_project_stats_reset();
#endif
        for (int i = 0; i < 10000; ++i) {
            uint64_t start = HAP_perf_get_qtimer_count();
            t.clock_pairs += HAP_perf_get_qtimer_count() - start;
        }
        for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
            const size_t count = (size_t)FIXED_PREFILL_ROWS * required_outputs[op];
            const struct fixed_encoding in = {meta.op[op].input_scale, meta.op[op].input_offset};
            const struct fixed_encoding out = {meta.op[op].output_scale, meta.op[op].output_offset};
            struct timings op_t = {0};
#ifdef FIXED_PREFILL_FULL_PROJECT_DETAIL
            struct detail_timings detail = {0};
#endif
            size_t op_checked = 0;
#ifdef FIXED_PREFILL_FULL_PROJECT_BLOCKS_STATS
            size_t op_fast = 0, op_fallback = 0;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
            (void)in;
#endif
            for (size_t row = 0; row < TOTAL_ROWS; row += FIXED_PREFILL_ROWS) {
                const uint16_t *x = input[op] + row * required_widths[op];
                uint64_t start = HAP_perf_get_qtimer_count();
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
                if (fixed_prefill_hmx_project_codes(hmx, op, x, FIXED_PREFILL_ROWS,
                                                    channels[op], out, codes)) goto done;
                const uint64_t elapsed = HAP_perf_get_qtimer_count() - start;
                t.direct += elapsed;
                op_t.direct += elapsed;
#else
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
                const int32_t *sums = NULL;
#else
                const int64_t *sums = NULL;
#endif
#ifdef FIXED_PREFILL_FULL_PROJECT_DETAIL
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
                if (detail_project_blocks(hmx, op, x, FIXED_PREFILL_ROWS, &sums, &detail)) goto done;
#else
                if (detail_project(hmx, op, x, FIXED_PREFILL_ROWS, &sums, &detail)) goto done;
#endif
#else
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
                if (fixed_prefill_hmx_project_blocks(hmx, op, x, FIXED_PREFILL_ROWS, &sums)) goto done;
#else
                if (fixed_prefill_hmx_project(hmx, op, x, FIXED_PREFILL_ROWS, &sums)) goto done;
#endif
#endif
                uint64_t elapsed = HAP_perf_get_qtimer_count() - start;
                t.production += elapsed;
                op_t.production += elapsed;
                start = HAP_perf_get_qtimer_count();
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_CACHED
                (void)in;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_BLOCKS32
#ifdef FIXED_PREFILL_FULL_PROJECT_SOA_HVX
                if (rep & 1) {
#ifdef FIXED_PREFILL_PROJECT_STATS
                    fixed_prefill_project_stats_reset();
#endif
                    if (project_soa_blocks(sums, FIXED_PREFILL_ROWS, required_outputs[op], out,
                                           channels[op], &soa[op], stage,
                                           (size_t)FIXED_PREFILL_ROWS * MAX_OUTPUTS, soa_codes)) goto done;
#ifdef FIXED_PREFILL_PROJECT_STATS
                    {
                        struct project_requant_stats cur = {0};
                        fixed_prefill_project_requant_stats(&cur);
                        soa_totals.total_codes += cur.total_codes;
                        soa_totals.vector_blocks += cur.vector_blocks;
                        soa_totals.vector_all_good += cur.vector_all_good;
                        soa_totals.vector_with_fallback += cur.vector_with_fallback;
                        soa_totals.invalid_lanes += cur.invalid_lanes;
                        soa_totals.scalar_executed_lanes += cur.scalar_executed_lanes;
                        soa_totals.exact_double_fallbacks += cur.exact_double_fallbacks;
                    }
#endif
                    elapsed = HAP_perf_get_qtimer_count() - start;
                    t.direct += elapsed;
                    op_t.direct += elapsed;
                    start = HAP_perf_get_qtimer_count();
                }
#endif
                if (fixed_prefill_project_blocks_prepared(sums, FIXED_PREFILL_ROWS,
                                                          required_outputs[op], out,
                                                          channels[op], stage,
                                                          (size_t)FIXED_PREFILL_ROWS * MAX_OUTPUTS,
                                                          codes)) goto done;
#else
                if (fixed_prefill_project_prepared(sums, FIXED_PREFILL_ROWS, required_outputs[op],
                                                   out, channels[op], stage,
                                                   (size_t)FIXED_PREFILL_ROWS * MAX_OUTPUTS, codes)) goto done;
#endif
#else
                if (fixed_prefill_project_codes(sums, hmx->op[op].row_sums, scales[op],
                                                FIXED_PREFILL_ROWS, required_outputs[op],
                                                in, out, codes)) goto done;
#endif
                elapsed = HAP_perf_get_qtimer_count() - start;
                t.requant += elapsed;
                op_t.requant += elapsed;
#ifdef FIXED_PREFILL_FULL_PROJECT_SOA_HVX
                if (!(rep & 1)) {
                    start = HAP_perf_get_qtimer_count();
#ifdef FIXED_PREFILL_PROJECT_STATS
                    fixed_prefill_project_stats_reset();
#endif
                    if (project_soa_blocks(sums, FIXED_PREFILL_ROWS, required_outputs[op], out,
                                           channels[op], &soa[op], stage,
                                           (size_t)FIXED_PREFILL_ROWS * MAX_OUTPUTS, soa_codes)) goto done;
#ifdef FIXED_PREFILL_PROJECT_STATS
                    {
                        struct project_requant_stats cur = {0};
                        fixed_prefill_project_requant_stats(&cur);
                        soa_totals.total_codes += cur.total_codes;
                        soa_totals.vector_blocks += cur.vector_blocks;
                        soa_totals.vector_all_good += cur.vector_all_good;
                        soa_totals.vector_with_fallback += cur.vector_with_fallback;
                        soa_totals.invalid_lanes += cur.invalid_lanes;
                        soa_totals.scalar_executed_lanes += cur.scalar_executed_lanes;
                        soa_totals.exact_double_fallbacks += cur.exact_double_fallbacks;
                    }
#endif
                    elapsed = HAP_perf_get_qtimer_count() - start;
                    t.direct += elapsed;
                    op_t.direct += elapsed;
                }
#endif
#ifdef FIXED_PREFILL_FULL_PROJECT_BLOCKS_STATS
                for (size_t i = 0; i < count; ++i) {
                    const size_t col = i % (size_t)required_outputs[op];
                    const int64_t blocks = (int64_t)sums[i] + channels[op][col].blocks;
                    uint16_t fast_code;
                    if (fixed_prefill_integer_requant(blocks, channels[op][col].integer_multiplier,
                                                       out.offset, &fast_code)) {
                        if (fast_code != codes[i]) goto done;
                        ++op_fast;
                    } else {
                        ++op_fallback;
                    }
                }
#endif
#endif
                for (size_t i = 0; i < count; ++i) {
                    const uint16_t want = expected[op][row * required_outputs[op] + i];
                    if (codes[i] != want) {
                        fprintf(report, "code_mismatch op=%s row=%zu index=%zu actual=%u expected=%u\n",
                                names[op], row, i, codes[i], want);
                        goto done;
                    }
#ifdef FIXED_PREFILL_FULL_PROJECT_SOA_HVX
                    if (soa_codes[i] != want) {
                        fprintf(report, "soa_mismatch op=%s row=%zu index=%zu actual=%u expected=%u\n",
                                names[op], row, i, soa_codes[i], want);
                        goto done;
                    }
#endif
                }
                checked += count;
                op_checked += count;
            }
            fprintf(report,
                    "op_rep=%d op=%s codes_checked=%zu production=%llu requant=%llu direct=%llu\n",
                    rep, names[op], op_checked, (unsigned long long)op_t.production,
                    (unsigned long long)op_t.requant, (unsigned long long)op_t.direct);
#ifdef FIXED_PREFILL_FULL_PROJECT_BLOCKS_STATS
            if (op_fast + op_fallback != op_checked) goto done;
            fprintf(report, "blockstats_rep=%d op=%s fast=%zu fallback=%zu\n",
                    rep, names[op], op_fast, op_fallback);
#endif
#ifdef FIXED_PREFILL_FULL_PROJECT_DETAIL
            fprintf(report,
                    "detail_rep=%d op=%s pack=%llu weight=%llu clear=%llu hmx=%llu "
                    "readback=%llu merge=%llu requant=%llu\n",
                    rep, names[op], (unsigned long long)detail.pack,
                    (unsigned long long)detail.weight, (unsigned long long)detail.clear,
                    (unsigned long long)detail.hmx, (unsigned long long)detail.readback,
                    (unsigned long long)detail.merge, (unsigned long long)op_t.requant);
#endif
        }
        fprintf(report, "rep=%d phase=%s codes_checked=%zu production=%llu requant=%llu direct=%llu clock_pairs=%llu",
                rep, rep ? "measured" : "warmup", checked, (unsigned long long)t.production,
                (unsigned long long)t.requant, (unsigned long long)t.direct,
                (unsigned long long)t.clock_pairs);
#ifdef FIXED_PREFILL_PROJECT_STATS
        uint64_t fast, fallback;
        fixed_prefill_project_stats(&fast, &fallback);
        fprintf(report, " fast=%llu fallback=%llu", (unsigned long long)fast, (unsigned long long)fallback);
#ifdef FIXED_PREFILL_FULL_PROJECT_SOA_HVX
        fprintf(report,
                " soa_total=%llu vec_blocks=%llu vec_good=%llu vec_fb=%llu invalid_lanes=%llu scalar_lanes=%llu exact_double=%llu",
                (unsigned long long)soa_totals.total_codes,
                (unsigned long long)soa_totals.vector_blocks,
                (unsigned long long)soa_totals.vector_all_good,
                (unsigned long long)soa_totals.vector_with_fallback,
                (unsigned long long)soa_totals.invalid_lanes,
                (unsigned long long)soa_totals.scalar_executed_lanes,
                (unsigned long long)soa_totals.exact_double_fallbacks);
#endif
#endif
        fputc('\n', report);
        fflush(report);
    }
    rc = 0;
done:
    fprintf(report, "FULL_PROJECT_PROBE status=%d", rc ? 1 : 0);
    if (rc) fprintf(report, " failure=%s", failure_stage);
    fputc('\n', report);
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_CACHED
#ifdef FIXED_PREFILL_FULL_PROJECT_SOA_HVX
    for (int op = FIXED_PREFILL_OPS - 1; op >= 0; --op) free(soa_memory[op]);
#endif
    for (int op = FIXED_PREFILL_OPS - 1; op >= 0; --op) free(channels[op]);
#ifndef DECODER_BLOCK_FIXED_T512_PROJ_DIRECT
    free(stage);
#endif
#endif
    if (wf) fclose(wf);
    if (locked) fixed_prefill_hmx_unlock(hmx);
    fixed_prefill_hmx_destroy(hmx);
#ifdef FIXED_PREFILL_FULL_PROJECT_SOA_HVX
    free(soa_codes);
#endif
    free(codes);
    for (int op = FIXED_PREFILL_OPS - 1; op >= 0; --op) {
        free(expected[op]);
        free(input[op]);
        free(scales[op]);
        free(weights[op]);
    }
    if (fclose(report)) return 1;
    return 0;
}
