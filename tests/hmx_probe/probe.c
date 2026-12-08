// HMX 投影探针（QuRT 模拟器与真机共用）。S[t][n] = Σ_k w[n][k]·aq[t][k]，与 decoder_linear_dot 和标量 INT64 逐位核对。
// 激活拆成 a = lo + 256·hu - 32768（lo、hu 均为 u8）。每个输出 tile、每个平面在 HMX INT32 累加器里
// 走完全部 K 后只读回一次：K <= 4864、|w| <= 127 时 |和| <= 4864·127·255 < 2^31。
// 搬运：片上内存只用 HVX 整向量读写。权重预先排成 HMX 布局（建块时一次，不计时），搬入时预取下一块；
// 激活拆平面与排 tile 合成一步（4 个 token 的 128 字节做 32 字节块转置）；累加器读回是行主序 [64][32]
// INT32，在片上内存里直接用 HVX 合并成 INT64。
// 计时用 qtimer（19.2 MHz），每个用例 1 次预热加 REPS 次，三臂（HMX、单线程 HVX、四线程 HVX）交替执行。
// 参数：argv[1] 给出时报告写入该文件，否则写 stdout。
// HMX_PROBE_MUT 构建故意去掉权重行和修正，用于确认核对能发现错误。
#include <HAP_perf.h>
#include <hexagon_types.h>
#include <hexkl_micro.h>
#include <hvx_hexagon_protos.h>
#include <qurt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "linear_hvx.h"

enum { ROWS = 64, TILE = 32, MAX_K = 4864 };
enum { ACT_TILE = ROWS * TILE, WEIGHT_TILE = TILE * TILE, RESULT_BYTES = ROWS * TILE * 4 };
enum { LO_AT = 0, HI_AT = LO_AT + MAX_K / TILE * ACT_TILE, WEIGHT_AT = HI_AT + MAX_K / TILE * ACT_TILE,
       RESULT_AT = WEIGHT_AT + MAX_K / TILE * WEIGHT_TILE, CONFIG_AT = RESULT_AT + 2 * RESULT_BYTES };
enum { ACT_LOAD, WEIGHT_LOAD, MATMUL, READBACK, MERGE, STAGES };
#ifndef HMX_PROBE_REPS
#define HMX_PROBE_REPS 5
#endif
enum { REPS = HMX_PROBE_REPS, PARTS = 4, STACK = 8192 };

static uint8_t *vtcm;
static FILE *report;
#define SAY(...) do { fprintf(report, __VA_ARGS__); fflush(report); } while (0)

// 与默认实现相同的切分：按输出行分四段，每段每 64 行一组服务全部 token；调用线程做第 0 段。
static struct {
    const int8_t *w;
    const int16_t *aq;
    int64_t *s;
    int n, k, t, quit;
} job;
static struct worker {
    uint8_t lo[MAX_K] __attribute__((aligned(128)));
    uint8_t hi[MAX_K] __attribute__((aligned(128)));
    uint8_t stack[STACK] __attribute__((aligned(128)));
    qurt_sem_t start, done;
    qurt_thread_t id;
    int part;
} workers[PARTS];

static void hvx_part(struct worker *me) {
    const int m = job.n / PARTS, begin = me->part * m;
    for (int o = begin; o < begin + m; o += 64) {
        const int rows = begin + m - o < 64 ? begin + m - o : 64;
        for (int t = 0; t < job.t; ++t)
            decoder_linear_dot(job.w + (size_t)o * job.k, job.aq + (size_t)t * job.k, job.k, rows, me->lo, (int8_t *)me->hi,
                               job.s + (size_t)t * job.n + o, 0, 0, job.w + (size_t)job.n * job.k);
    }
}

static void worker_main(void *arg) {
    struct worker *me = arg;
    for (;;) {
        qurt_sem_down(&me->start);
        if (job.quit)
            break;
        hvx_part(me);
        qurt_sem_up(&me->done);
    }
    qurt_thread_exit(0);
}

static int pool_start(void) {
    const int priority = qurt_thread_get_priority(qurt_thread_get_id());
    for (int i = 1; i < PARTS; ++i) {
        struct worker *w = &workers[i];
        w->part = i;
        qurt_sem_init_val(&w->start, 0);
        qurt_sem_init_val(&w->done, 0);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_size(&attr, STACK);
        qurt_thread_attr_set_stack_addr(&attr, w->stack);
        qurt_thread_attr_set_priority(&attr, priority);
        if (qurt_thread_create(&w->id, &attr, worker_main, w))
            return -1;
    }
    return 0;
}

static void pool_stop(void) {
    job.quit = 1;
    for (int i = 1; i < PARTS; ++i) {
        int status;
        qurt_sem_up(&workers[i].start);
        qurt_thread_join(workers[i].id, &status);
    }
}

static void hvx_four(void) {
    for (int i = 1; i < PARTS; ++i)
        qurt_sem_up(&workers[i].start);
    hvx_part(&workers[0]);
    for (int i = 1; i < PARTS; ++i)
        qurt_sem_down(&workers[i].done);
}

static uint64_t median(uint64_t *v) {
    for (int i = 1; i < REPS; ++i)
        for (int j = i; j && v[j] < v[j - 1]; --j) {
            const uint64_t x = v[j];
            v[j] = v[j - 1];
            v[j - 1] = x;
        }
    return v[REPS / 2];
}

static double us(uint64_t ticks) {
    return ticks / 19.2;
}

static void *aligned(size_t bytes) {
    void *p = memalign(2048, bytes);
    if (!p) {
        SAY("HMX_PROBE out of memory\n");
        exit(2);
    }
    memset(p, 0, bytes);
    return p;
}

// bytes 为 128 的倍数，两端 128 字节对齐。
static void copy_vectors(void *to, const void *from, int bytes) {
    for (int i = 0; i < bytes / 128; ++i)
        ((HVX_Vector *)to)[i] = ((const HVX_Vector *)from)[i];
}

// v[j] 是第 j 个 token 的 128 字节（4 个 K tile 各 32 字节）；转置后写到这 4 个 tile 的同 4 行。
static void store_rows(uint8_t *to, const HVX_Vector v[4]) {
    const HVX_VectorPair ab = Q6_W_vshuff_VVR(v[1], v[0], 32), cd = Q6_W_vshuff_VVR(v[3], v[2], 32);
    const HVX_VectorPair even = Q6_W_vshuff_VVR(Q6_V_lo_W(cd), Q6_V_lo_W(ab), 64);
    const HVX_VectorPair odd = Q6_W_vshuff_VVR(Q6_V_hi_W(cd), Q6_V_hi_W(ab), 64);
    *(HVX_Vector *)(to) = Q6_V_lo_W(even);
    *(HVX_Vector *)(to + ACT_TILE) = Q6_V_lo_W(odd);
    *(HVX_Vector *)(to + 2 * ACT_TILE) = Q6_V_hi_W(even);
    *(HVX_Vector *)(to + 3 * ACT_TILE) = Q6_V_hi_W(odd);
}

// 只写前 ceil4(t) 行；其余行的旧内容只影响不读取的输出行，且任意 u8 都在累加界内。
static void load_activation(const int16_t *aq, int k, int t) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x00FF00FF), flip = Q6_V_vsplat_R((int)0x80808080u);
    for (int r = 0; r < t; r += 4)
        for (int block = 0; block < k / 128; ++block) {
            HVX_Vector lo[4], hu[4];
            for (int j = 0; j < 4; ++j) {
                if (r + j >= t) {
                    lo[j] = hu[j] = Q6_V_vzero();
                    continue;
                }
                const HVX_Vector *a = (const HVX_Vector *)(aq + (size_t)(r + j) * k) + 2 * block;
                const HVX_Vector a0 = a[0], a1 = a[1];
                lo[j] = Q6_Vub_vpack_VhVh_sat(Q6_V_vand_VV(a1, mask), Q6_V_vand_VV(a0, mask));
                hu[j] = Q6_V_vxor_VV(Q6_Vb_vpack_VhVh_sat(Q6_Vh_vasr_VhR(a1, 8), Q6_Vh_vasr_VhR(a0, 8)), flip);
            }
            const int at = 4 * block * ACT_TILE + r * TILE;
            store_rows(vtcm + LO_AT + at, lo);
            store_rows(vtcm + HI_AT + at, hu);
        }
}

// 32 个输出：S = L + 256·(H − 128·Σw)，按 INT64 写出。H − 128·Σw 在 INT32 内。
static void merge_row(const HVX_Vector *low, const HVX_Vector *high, HVX_Vector w_sum, int64_t *s) {
    const HVX_Vector l = *low;
#ifdef HMX_PROBE_MUT
    (void)w_sum;
    const HVX_Vector h = *high;
#else
    const HVX_Vector h = Q6_Vw_vsub_VwVw(*high, Q6_Vw_vasl_VwR(w_sum, 7));
#endif
    const HVX_Vector shifted = Q6_Vw_vasl_VwR(h, 8), sum = Q6_Vw_vadd_VwVw(l, shifted);
    HVX_Vector top = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(l, 31), Q6_Vw_vasr_VwR(h, 24));
    top = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VuwVuw(shifted, sum), top, Q6_V_vsplat_R(1));
    const HVX_VectorPair out = Q6_W_vshuff_VVR(top, sum, -4);
    ((HVX_Vector *)s)[0] = Q6_V_lo_W(out);
    ((HVX_Vector *)s)[1] = Q6_V_hi_W(out);
}

// wh 为按 (输出 tile, K tile) 顺序排好的 HMX 权重 tile；t <= 64；n、k 为 32 的倍数，k 另为 128 的倍数。
static int hmx_dot(const uint8_t *wh, const int32_t *w_sum, const int16_t *aq, int k, int n, int t, int64_t *s,
                   uint64_t *ticks) {
    const int chunk = k / TILE * WEIGHT_TILE;
    int rc = 0;
    uint64_t at = HAP_perf_get_qtimer_count(), now;
#define MARK(stage) do { now = HAP_perf_get_qtimer_count(); ticks[stage] += now - at; at = now; } while (0)
    load_activation(aq, k, t);
    MARK(ACT_LOAD);
    for (int c = 0; !rc && c < n / TILE; ++c) {
        if (c + 1 < n / TILE)
            decoder_linear_prefetch(wh + (size_t)(c + 1) * chunk, chunk);
        copy_vectors(vtcm + WEIGHT_AT, wh + (size_t)c * chunk, chunk);
        MARK(WEIGHT_LOAD);
        for (int plane = 0; !rc && plane < 2; ++plane) {
            const int act = plane ? HI_AT : LO_AT;
            hexkl_micro_hmx_acc_clear_int32();
            for (int g = 0; !rc && g < k / TILE; ++g)
                rc = hexkl_micro_hmx_mm_u8i8(vtcm, act + g * ACT_TILE, WEIGHT_AT + g * WEIGHT_TILE);
            MARK(MATMUL);
            if (!rc)
                rc = hexkl_micro_hmx_acc_read_int32(vtcm, CONFIG_AT, RESULT_AT + plane * RESULT_BYTES);
            MARK(READBACK);
        }
        const HVX_Vector sums = *(const HVX_Vector *)(w_sum + c * TILE);
        for (int row = 0; !rc && row < t; ++row)
            merge_row((const HVX_Vector *)(vtcm + RESULT_AT) + row,
                      (const HVX_Vector *)(vtcm + RESULT_AT + RESULT_BYTES) + row, sums,
                      s + (size_t)row * n + c * TILE);
        MARK(MERGE);
    }
#undef MARK
    return rc;
}

static uint32_t state = 0x2545F491;
static uint32_t random_u32(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static int run_case(const char *name, int n, int k, int t, int extreme) {
    int8_t *w = aligned((size_t)n * k), *wt = aligned((size_t)n * k);
    uint8_t *wh = aligned((size_t)n * k);
    int16_t *aq = aligned((size_t)t * k * 2);
    uint8_t *hvx_lo = aligned(k), *hvx_hi = aligned(k);
    int32_t *w_sum = aligned((size_t)n * 4);
    int64_t *hmx = aligned((size_t)t * n * 8), *hvx = aligned((size_t)t * n * 8), *four = aligned((size_t)t * n * 8);

    for (int i = 0; i < n; ++i)
        for (int j = 0; j < k; ++j) {
            // extreme：整行同号满幅，分别压到两个平面累加器和 INT64 合并的两端。
            const int8_t v = extreme ? (i & 1 ? -127 : 127) : (int8_t)((int)(random_u32() % 255) - 127);
            w[(size_t)i * k + j] = v;
            wt[(size_t)j * n + i] = v;
            w_sum[i] += v;
        }
    for (size_t x = 0; x < (size_t)t * k; ++x)
        aq[x] = extreme ? ((x / k) & 1 ? 32767 : -32768) : (int16_t)random_u32();

    SAY("BEGIN %s N=%d K=%d T=%d\n", name, n, k, t);
    job.w = w;
    job.aq = aq;
    job.s = four;
    job.n = n;
    job.k = k;
    job.t = t;

    for (int c = 0; c < n / TILE; ++c)
        for (int g = 0; g < k / TILE; ++g)
            if (hexkl_micro_hmx_rm_to_wh_i8(wh, ((size_t)c * (k / TILE) + g) * WEIGHT_TILE, wt, g, c, n))
                return 1;

    // pass 0 只预热缓存。
    uint64_t stage[STAGES][REPS], total[REPS], one[REPS], par[REPS], ticks[STAGES];
    int rc = 0;
    for (int pass = 0; !rc && pass <= REPS; ++pass) {
        memset(ticks, 0, sizeof(ticks));
        memset(hmx, 0xa5, (size_t)t * n * 8);
        memset(hvx, 0xa5, (size_t)t * n * 8);
        memset(four, 0xa5, (size_t)t * n * 8);
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        rc = hmx_dot(wh, w_sum, aq, k, n, t, hmx, ticks);
        const uint64_t t1 = HAP_perf_get_qtimer_count();
        for (int row = 0; row < t; ++row)
            decoder_linear_dot(w, aq + (size_t)row * k, k, n, hvx_lo, (int8_t *)hvx_hi, hvx + (size_t)row * n, 0, 0,
                               w + (size_t)n * k);
        const uint64_t t2 = HAP_perf_get_qtimer_count();
        hvx_four();
        const uint64_t t3 = HAP_perf_get_qtimer_count();
        if (pass) {
            for (int i = 0; i < STAGES; ++i)
                stage[i][pass - 1] = ticks[i];
            total[pass - 1] = t1 - t0;
            one[pass - 1] = t2 - t1;
            par[pass - 1] = t3 - t2;
        }
    }

    long bad_hmx = 0, bad_hvx = 0, bad_four = 0;
    for (int row = 0; row < t; ++row)
        for (int i = 0; i < n; ++i) {
            int64_t want = 0;
            for (int j = 0; j < k; ++j)
                want += (int32_t)w[(size_t)i * k + j] * aq[(size_t)row * k + j];
            bad_hmx += hmx[(size_t)row * n + i] != want;
            bad_hvx += hvx[(size_t)row * n + i] != want;
            bad_four += four[(size_t)row * n + i] != want;
        }

    if (!rc) {
        uint64_t m[STAGES];
        for (int i = 0; i < STAGES; ++i)
            m[i] = median(stage[i]);
        const uint64_t hmx_mid = median(total), one_mid = median(one), par_mid = median(par);
        // 中位数之后数组已排序，首尾即最小、最大。
        SAY("CASE %s N=%d K=%d T=%d hmx_bad=%ld hvx_bad=%ld hvx4_bad=%ld us act=%.1f weight=%.1f matmul=%.1f "
            "readback=%.1f merge=%.1f hmx=%.1f hmx_min=%.1f hmx_max=%.1f hvx1=%.1f hvx4=%.1f hvx4_min=%.1f hvx4_max=%.1f\n",
            name, n, k, t, bad_hmx, bad_hvx, bad_four, us(m[ACT_LOAD]), us(m[WEIGHT_LOAD]), us(m[MATMUL]),
            us(m[READBACK]), us(m[MERGE]), us(hmx_mid), us(total[0]), us(total[REPS - 1]), us(one_mid), us(par_mid),
            us(par[0]), us(par[REPS - 1]));
    } else {
        SAY("CASE %s N=%d K=%d T=%d rc=%d\n", name, n, k, t, rc);
    }
    free(w); free(wt); free(wh); free(aq); free(hvx_lo); free(hvx_hi);
    free(w_sum); free(hmx); free(hvx); free(four);
    return rc || bad_hmx || bad_hvx || bad_four;
}

int main(int argc, char **argv) {
    report = argc > 1 ? fopen(argv[1], "w") : stdout;
    if (!report)
        return 4;
    uint32_t size = 0, fp16_rate = 0;
    if (hexkl_micro_hw_init(&vtcm, &size, &fp16_rate) || !vtcm)
        return 2;
    const uint32_t need = CONFIG_AT + hexkl_micro_hmx_config_size();
    SAY("VTCM size=%u need=%u\n", (unsigned)size, (unsigned)need);
    if (need > size || pool_start() || hexkl_micro_hmx_lock())
        return 3;
    SAY("LOCKED\n");
    int rc = hexkl_micro_hmx_setup_acc_read_int32(vtcm, CONFIG_AT), cases = 0, failed = 0;
    static const struct { const char *name; int n, k; } shapes[] = {
        {"k_v", 128, 896}, {"q_o", 896, 896}, {"gate_up", 4864, 896}, {"down", 896, 4864}};
    static const int tokens[] = {1, 8, 32, 64};
    for (int i = 0; !rc && i < 4; ++i)
        for (int j = 0; j < 4; ++j, ++cases)
            failed += run_case(shapes[i].name, shapes[i].n, shapes[i].k, tokens[j], 0);
    for (int j = 0; !rc && j < 2; ++j, ++cases)
        failed += run_case("extreme", 128, 4864, j ? 64 : 2, 1);
    const int unlock = hexkl_micro_hmx_unlock();
    pool_stop();
    SAY("HMX_PROBE cases=%d failed=%d setup=%d unlock=%d\n", cases, failed, rc, unlock);
    if (report != stdout)
        fclose(report);
    return rc || failed || unlock;
}
