// 带宽探针：同一进程里测 DSP 顺序读 DDR 的上限，以及产品代码的投影和整块调用。每次运行只做一个模式，
// 打印计时区间的 qtimer 起止，供与 sysMon 采样对齐。直接包含 decoder_block.c 以调用其内部投影函数。
// 用法：<报告文件> read <线程数> <是否预取> | proj <token 数> | decode <历史行数> | prefill
#include "../../../../src/dynamic/dsp/decoder_block.c"
#include <HAP_perf.h>
#include <HAP_power.h>
#include <qurt.h>
#include <stdio.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

enum { LOOP_SECONDS = 6, READ_BYTES = 64 << 20, CHUNK = 32 << 10, MAX_THREADS = 6, STACK = 8192 };
static FILE *report;
#define SAY(...) do { fprintf(report, __VA_ARGS__); fflush(report); } while (0)

static int vote_turbo(void) {
    HAP_power_request_t request;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_apptype;
    request.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if (HAP_power_set((void *)&report, &request)) return -1;
    memset(&request, 0, sizeof(request));
    request.type = HAP_power_set_DCVS_v3;
    request.dcvs_v3.set_dcvs_enable = TRUE;
    request.dcvs_v3.dcvs_enable = FALSE;
    request.dcvs_v3.set_core_params = TRUE;
    request.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_TURBO;
    request.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_TURBO;
    request.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO;
    request.dcvs_v3.set_bus_params = TRUE;
    request.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_TURBO;
    request.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_TURBO;
    request.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO;
    return HAP_power_set((void *)&report, &request);
}

static uint64_t ticks(void) { return HAP_perf_get_qtimer_count(); }
static const double HZ = 19200000.0;

// ---- 顺序读上限 ----
struct reader {
    const uint8_t *begin;
    size_t bytes;
    int prefetch;
    uint64_t until, passes;
    uint32_t sink;
};

static void read_main(void *arg) {
    struct reader *r = arg;
    HVX_Vector acc = Q6_V_vzero();
    do {
        for (size_t at = 0; at < r->bytes; at += CHUNK) {
            if (r->prefetch && at + CHUNK < r->bytes) decoder_linear_prefetch(r->begin + at + CHUNK, CHUNK);
            const HVX_Vector *v = (const HVX_Vector *)(r->begin + at);
            for (int i = 0; i < CHUNK / 128; i += 4)
                acc = Q6_V_vxor_VV(acc, Q6_V_vxor_VV(Q6_V_vxor_VV(v[i], v[i + 1]), Q6_V_vxor_VV(v[i + 2], v[i + 3])));
        }
        ++r->passes;
    } while (ticks() < r->until);
    r->sink = Q6_R_vextract_VR(acc, 0);
    qurt_thread_exit(0);
}

static int read_mode(int threads, int prefetch) {
    uint8_t *buffer = memalign(128, READ_BYTES);
    char *stacks = memalign(128, MAX_THREADS * STACK);
    if (!buffer || !stacks || threads < 1 || threads > MAX_THREADS) return -1;
    memset(buffer, 1, READ_BYTES);
    struct reader r[MAX_THREADS];
    qurt_thread_t id[MAX_THREADS];
    const size_t share = (size_t)READ_BYTES / threads / CHUNK * CHUNK;
    const uint64_t start = ticks();
    for (int i = 0; i < threads; ++i) {
        r[i] = (struct reader){buffer + (size_t)i * share, share, prefetch, start + (uint64_t)(LOOP_SECONDS * HZ), 0, 0};
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, stacks + i * STACK);
        qurt_thread_attr_set_stack_size(&attr, STACK);
        qurt_thread_attr_set_priority(&attr, qurt_thread_get_priority(qurt_thread_get_id()));
        if (qurt_thread_create(&id[i], &attr, read_main, &r[i])) return -1;
    }
    double bytes = 0;
    for (int i = 0; i < threads; ++i) {
        int status;
        qurt_thread_join(id[i], &status);
        bytes += (double)r[i].passes * r[i].bytes;
    }
    const uint64_t end = ticks();
    SAY("RESULT read threads=%d prefetch=%d GBps=%.2f start=%llu end=%llu\n", threads, prefetch,
        bytes / ((end - start) / HZ) / 1e9, (unsigned long long)start, (unsigned long long)end);
    free(stacks);
    free(buffer);
    return 0;
}

// ---- 产品代码 ----
static uint32_t state = 1;
static uint32_t next_random(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static struct decoder_block *make_block(void) {
    int8_t *w = memalign(128, DECODER_BLOCK_WEIGHT_BYTES);
    float *constants = memalign(128, DECODER_BLOCK_CONSTANT_BYTES);
    if (!w || !constants) return NULL;
    int8_t *at = w;
    for (int op = 0; op < PROJECTIONS; ++op) {
        for (size_t i = 0; i < (size_t)widths[op] * outputs[op]; ++i) at[i] = (int8_t)((int)(next_random() % 255) - 127);
        at += (size_t)widths[op] * outputs[op];
        for (int n = 0; n < outputs[op]; ++n) ((float *)at)[n] = 1e-4f;
        at += (size_t)outputs[op] * 4;
    }
    memset(constants, 0, DECODER_BLOCK_CONSTANT_BYTES);
    for (int i = 0; i < 2 * H; ++i) constants[i] = 1.0f;
    float *table = constants + 3 * H + 2 * V;
    for (size_t i = 0; i < (size_t)DECODER_BLOCK_ROPE_ROWS * D; ++i) table[i] = i % D < D / 2 ? 1.0f : 0.0f;
    struct decoder_block *b = NULL;
    return decoder_block_create(w, constants, &b) ? NULL : b;
}

static float hidden[DECODER_BLOCK_BATCH * H], out[DECODER_BLOCK_BATCH * H];

static int proj_mode(struct decoder_block *b, int tokens) {
    if (tokens != 1 && tokens != 8 && tokens != 32) return -1;
    for (int i = 0; i < F; ++i) b->aq[i] = (int16_t)next_random();
    for (int i = 0; i < tokens * F; ++i) b->pf_aq[i] = (int16_t)next_random();
    for (int i = 0; i < tokens; ++i) b->pf_scale[i] = 3e-5f;
#ifdef DECODER_BLOCK_HMX
    if (decoder_hmx_lock(b->hmx)) return -1;
#endif
    int rc = 0;
    uint64_t steps = 0, start = ticks(), end = start;
    double bytes_per_step = 0;
    for (int op = 0; op < PROJECTIONS; ++op) bytes_per_step += (double)widths[op] * outputs[op];
    while (!rc && end - start < (uint64_t)(LOOP_SECONDS * HZ)) {
        for (int op = 0; !rc && op < PROJECTIONS; ++op)
            rc = tokens == 1 ? project(b, op, 3e-5f, b->pf_z[0]) : block_project(b, op, tokens, b->pf_z[0], F, 0);
        ++steps;
        end = ticks();
    }
#ifdef DECODER_BLOCK_HMX
    decoder_hmx_unlock(b->hmx);
#endif
    const double seconds = (end - start) / HZ;
    SAY("RESULT proj tokens=%d rc=%d us_per_pass=%.1f weight_GBps=%.2f start=%llu end=%llu\n", tokens, rc,
        seconds / steps * 1e6, bytes_per_step * steps / seconds / 1e9, (unsigned long long)start, (unsigned long long)end);
    return rc;
}

// history < 0 表示 prefill：从 0 起一次 512 行。否则在该历史长度上反复单行解码。
static int block_mode(struct decoder_block *b, int history) {
    for (int i = 0; i < DECODER_BLOCK_BATCH * H; ++i) hidden[i] = (float)(int)(next_random() % 2001 - 1000) * 1e-3f;
    for (int done = 0; done < history;) {
        const int rows = history - done < DECODER_BLOCK_BATCH ? history - done : DECODER_BLOCK_BATCH;
        if (decoder_block_run(b, done, rows, hidden, out)) return -1;
        done += rows;
    }
    const int rows = history < 0 ? DECODER_BLOCK_BATCH : 1, base = history < 0 ? 0 : history;
    int rc = 0;
    uint64_t calls = 0, start = ticks(), end = start;
    while (!rc && end - start < (uint64_t)(LOOP_SECONDS * HZ)) {
        decoder_block_reset(b, base);
        rc = decoder_block_run(b, base, rows, hidden, out);
        ++calls;
        end = ticks();
    }
    SAY("RESULT block history=%d rows=%d rc=%d ms_per_call=%.2f start=%llu end=%llu\n", history, rows, rc,
        (end - start) / HZ / calls * 1e3, (unsigned long long)start, (unsigned long long)end);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 3 || !(report = fopen(argv[1], "w"))) return 4;
    if (vote_turbo()) return 5;
    int rc = -1;
    if (!strcmp(argv[2], "read") && argc == 5) {
        rc = read_mode(atoi(argv[3]), atoi(argv[4]));
    } else {
        struct decoder_block *b = make_block();
        if (b) {
            if (!strcmp(argv[2], "proj") && argc == 4) rc = proj_mode(b, atoi(argv[3]));
            else if (!strcmp(argv[2], "decode") && argc == 4) rc = block_mode(b, atoi(argv[3]));
            else if (!strcmp(argv[2], "prefill")) rc = block_mode(b, -1);
            decoder_block_destroy(b);
        }
    }
    if (rc) SAY("FAILED rc=%d\n", rc);
    fclose(report);
    return rc != 0;
}
