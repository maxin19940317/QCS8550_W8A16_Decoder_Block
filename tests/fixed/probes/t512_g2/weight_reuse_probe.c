#define main full_project_original_main
#include "full_project_probe.c"
#undef main

enum { GROUP_ROWS = 8 };

struct reuse_times {
    uint64_t pack, copy, hmx, read, merge, total, copied;
};

static int reuse_project(struct fixed_prefill_hmx *h, int op, const uint16_t *input,
                         size_t group_rows, size_t cache_at, int64_t *output,
                         struct reuse_times *t) {
    const int width = h->op[op].width, outputs = h->op[op].outputs;
    const size_t stride = 2 * HI_AT;
    const size_t chunk = (size_t)width / TILE * WEIGHT_TILE;
    const uint64_t begin = HAP_perf_get_qtimer_count();
    for (size_t first = 0; first < TOTAL_ROWS; first += group_rows * FIXED_PREFILL_ROWS) {
        uint64_t start = HAP_perf_get_qtimer_count();
        for (size_t block = 0; block < group_rows; ++block)
            load_activation(h->vtcm + cache_at + block * stride,
                            input + (first + block * FIXED_PREFILL_ROWS) * width,
                            width, FIXED_PREFILL_ROWS);
        t->pack += HAP_perf_get_qtimer_count() - start;
        for (int tile = 0; tile < outputs / TILE; ++tile) {
            const uint8_t *weights = h->op[op].tiles + (size_t)tile * chunk;
            start = HAP_perf_get_qtimer_count();
            for (size_t i = 0; i < chunk / sizeof(HVX_Vector); ++i)
                ((HVX_Vector *)(h->vtcm + WEIGHT_AT))[i] = ((const HVX_Vector *)weights)[i];
            t->copy += HAP_perf_get_qtimer_count() - start;
            t->copied += chunk;
            for (size_t block = 0; block < group_rows; ++block) {
                for (int plane = 0; plane < 2; ++plane) {
                    const size_t activation = cache_at + block * stride + (plane ? HI_AT : LO_AT);
                    start = HAP_perf_get_qtimer_count();
                    hexkl_micro_hmx_acc_clear_int32();
                    for (int k = 0; k < width / TILE; ++k)
                        if (hexkl_micro_hmx_mm_u8i8(h->vtcm, (int)activation + k * ACT_TILE,
                                                    WEIGHT_AT + k * WEIGHT_TILE)) return -1;
                    t->hmx += HAP_perf_get_qtimer_count() - start;
                    start = HAP_perf_get_qtimer_count();
                    if (hexkl_micro_hmx_acc_read_int32(h->vtcm, CONFIG_AT,
                                                       RESULT_AT + plane * RESULT_BYTES)) return -1;
                    t->read += HAP_perf_get_qtimer_count() - start;
                }
                start = HAP_perf_get_qtimer_count();
                for (size_t row = 0; row < FIXED_PREFILL_ROWS; ++row)
                    merge_row((const HVX_Vector *)(h->vtcm + RESULT_AT) + row,
                              (const HVX_Vector *)(h->vtcm + RESULT_AT + RESULT_BYTES) + row,
                              output + (first + block * FIXED_PREFILL_ROWS + row) * outputs + tile * TILE);
                t->merge += HAP_perf_get_qtimer_count() - start;
            }
        }
    }
    t->total += HAP_perf_get_qtimer_count() - begin;
    return 0;
}

static int resize_resource(struct fixed_prefill_hmx *h, size_t group_rows,
                           size_t *cache_at, size_t *bytes) {
    const size_t config = hexkl_micro_hmx_config_size();
    if (config > SIZE_MAX - CONFIG_AT || CONFIG_AT + config > SIZE_MAX - 2047) return -1;
    *cache_at = (CONFIG_AT + config + 2047) & ~(size_t)2047;
    if (group_rows > (SIZE_MAX - *cache_at) / (2 * HI_AT)) return -1;
    *bytes = *cache_at + group_rows * (2 * HI_AT);
    if (*bytes > UINT32_MAX) return -1;
    HAP_compute_res_release(h->context);
    h->context = 0;
    h->vtcm = NULL;
    compute_res_attr_t attr;
    if (HAP_compute_res_attr_init(&attr) ||
        HAP_compute_res_attr_set_vtcm_param(&attr, (uint32_t)*bytes, 1) ||
        HAP_compute_res_attr_set_hmx_param(&attr, 1)) return -1;
    h->context = HAP_compute_res_acquire(&attr, ACQUIRE_TIMEOUT_US);
    if (!h->context) return -1;
    h->vtcm = HAP_compute_res_attr_get_vtcm_ptr(&attr);
    return h->vtcm ? 0 : -1;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *report = fopen(argv[2], "w"), *wf = NULL;
    if (!report) return 2;
    struct meta meta;
    int8_t *weights[FIXED_PREFILL_OPS] = {0};
    const int8_t *weight_ptrs[FIXED_PREFILL_OPS];
    uint16_t *input[FIXED_PREFILL_OPS] = {0};
    int64_t *reference = NULL, *actual = NULL;
    struct fixed_prefill_hmx *h = NULL;
    int rc = 1;
    if (read_exact(argv[1], "meta.bin", &meta, sizeof(meta)) ||
        memcmp(meta.magic, "FPF1", 4) || meta.version != 1 || meta.ops != FIXED_PREFILL_OPS ||
        meta.rows != TOTAL_ROWS || meta.reserved || meta.alignment_pad) goto done;
    char path[1024];
    int length = snprintf(path, sizeof(path), "%s/fixed_weights.bin", argv[1]);
    if (length <= 0 || (size_t)length >= sizeof(path) || !(wf = fopen(path, "rb"))) goto done;
    for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
        if (meta.op[op].width != (uint32_t)required_widths[op] ||
            meta.op[op].outputs != (uint32_t)required_outputs[op] ||
            meta.op[op].reserved0 || meta.op[op].reserved1) goto done;
        const size_t weight_count = (size_t)required_widths[op] * required_outputs[op];
        weights[op] = aligned_allocate(ALIGN, weight_count);
        if (!weights[op] || fread(weights[op], 1, weight_count, wf) != weight_count) goto done;
        for (int i = 0; i < required_outputs[op]; ++i) {
            float scale;
            if (fread(&scale, sizeof(scale), 1, wf) != 1) goto done;
        }
        weight_ptrs[op] = weights[op];
        const size_t input_bytes = (size_t)TOTAL_ROWS * required_widths[op] * sizeof(uint16_t);
        input[op] = aligned_allocate(ALIGN, input_bytes);
        length = snprintf(path, sizeof(path), "%s.input.u16", names[op]);
        if (!input[op] || length <= 0 || (size_t)length >= sizeof(path) ||
            read_exact(argv[1], path, input[op], input_bytes)) goto done;
    }
    const int trailing = fgetc(wf) != EOF;
    const int close_status = fclose(wf);
    wf = NULL;
    if (trailing || close_status) goto done;
    const size_t max_count = (size_t)TOTAL_ROWS * MAX_OUTPUTS;
    reference = aligned_allocate(ALIGN, max_count * sizeof(*reference));
    actual = aligned_allocate(ALIGN, max_count * sizeof(*actual));
    if (!reference || !actual) goto done;
    for (size_t group = 2; group <= GROUP_ROWS; group *= 2) {
        size_t cache_at = 0, vtcm_bytes = 0;
        if (fixed_prefill_hmx_create(weight_ptrs, required_widths, required_outputs, FIXED_PREFILL_OPS, &h))
            goto done;
        if (resize_resource(h, group, &cache_at, &vtcm_bytes)) {
            fprintf(report, "group=%zu resource=unavailable vtcm_bytes=%zu\n", group, vtcm_bytes);
            fixed_prefill_hmx_destroy(h);
            h = NULL;
            continue;
        }
        if (fixed_prefill_hmx_lock(h)) goto done;
        fprintf(report, "group=%zu resource=acquired vtcm_bytes=%zu cache_at=%zu\n", group, vtcm_bytes, cache_at);
        for (int op = 0; op < FIXED_PREFILL_OPS; ++op) {
            const size_t count = (size_t)TOTAL_ROWS * required_outputs[op];
            for (int rep = 0; rep <= REPEATS; ++rep) {
                uint64_t start = HAP_perf_get_qtimer_count(), baseline = 0;
                for (size_t row = 0; row < TOTAL_ROWS; row += FIXED_PREFILL_ROWS) {
                    const int64_t *sum = NULL;
                    if (fixed_prefill_hmx_project(h, op, input[op] + row * required_widths[op],
                                                  FIXED_PREFILL_ROWS, &sum)) goto done;
                    memcpy(reference + row * required_outputs[op], sum,
                           (size_t)FIXED_PREFILL_ROWS * required_outputs[op] * sizeof(*sum));
                }
                baseline = HAP_perf_get_qtimer_count() - start;
                struct reuse_times t = {0};
                if (reuse_project(h, op, input[op], group, cache_at, actual, &t) ||
                    memcmp(reference, actual, count * sizeof(*actual))) {
                    fprintf(report, "mismatch group=%zu op=%s rep=%d\n", group, names[op], rep);
                    goto done;
                }
                fprintf(report, "group=%zu op=%s rep=%d checked=%zu baseline=%llu total=%llu pack=%llu copy=%llu hmx=%llu read=%llu merge=%llu copied=%llu\n",
                        group, names[op], rep, count, (unsigned long long)baseline,
                        (unsigned long long)t.total, (unsigned long long)t.pack, (unsigned long long)t.copy,
                        (unsigned long long)t.hmx, (unsigned long long)t.read, (unsigned long long)t.merge,
                        (unsigned long long)t.copied);
                fflush(report);
            }
        }
        fixed_prefill_hmx_destroy(h);
        h = NULL;
    }
    fprintf(report, "WEIGHT_REUSE_PROBE status=0\n");
    rc = 0;
done:
    if (wf) fclose(wf);
    fixed_prefill_hmx_destroy(h);
    free(actual);
    free(reference);
    for (int op = FIXED_PREFILL_OPS - 1; op >= 0; --op) {
        free(input[op]);
        free(weights[op]);
    }
    if (fclose(report)) return 1;
    return rc;
}
