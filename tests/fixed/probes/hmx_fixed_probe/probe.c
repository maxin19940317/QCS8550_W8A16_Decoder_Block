// HMX 探针：固定路线的 GQA 注意力整数乘加（QuRT 模拟器与真机共用）。
// 每个 KV 头被 7 个 Q 头共用，所以每个 KV 头的打分是 7 行 × 64 维对 L 个 key，取值是 7 行 × L 对 L × 64。
//   打分：S[h][j] = Σ_i K8[j][i]·u[h][i]
//   取值：A[h][i] = Σ_j V8[j][i]·p[h][j]，另有 Σ_j V8[j][i]（行和，HMX 臂不算，可随缓存逐行累加）
// u、p 是无符号 U16 码，K8、V8 是无符号 U8。HMX 只做 u8 × i8：
//   u = lo + 256·hi（两个 u8 平面），权重取 w = K8 - 128（i8），Σ K8·u = Σ w·lo + 256·Σ w·hi + 128·Σu。
// 激活用 u - 32768 的中心化 int16 喂给既有的 load_activation（它给出 lo = u & 255、hi = u >> 8）。
// 累加范围：打分每平面 ≤ 64·128·255，取值每平面 ≤ L·128·255 (L ≤ 4096)，都在 INT32 内；取值的和
// 在概率总和约为 65535 时 < 2^32（与既有 uint32 实现同一前提），合并用 32 位回绕算术即可。
// HVX 对照臂复制 fixed_attention.c 的乘加内层循环，14 个头按既有方式分给四个线程。
// 计时用 qtimer（19.2 MHz），每个用例 1 次预热加 REPS 次。HMX 权重的 tile 排布在计时外
// （对应每行写入缓存时顺带做一次）。
// 另有投影 T=1 的形状（q/o、k/v、gate/up、down，run_projection）：权重本身是 int8，Σw·u = L + 256·H，没有修正项，
//   和超出 INT32，HVX 里合并成 INT64；HVX 对照臂复制 fixed_project.c（四段各一次 decoder_linear_dot，再加
//   32768·row_sum）。不含 FP64 换算与舍入（两臂相同，留在原处）。
// FXP_PROBE_MUT 构建故意破坏两处：注意力去掉 128·Σu 修正项，投影的高平面移位改成 7，用于确认核对能发现错误。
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

enum { ROWS = 64, TILE = 32, MAX_K = 4864, HEAD = 64, GROUPS = 2, HEADS = 14, GROUP = 7, CAP = 4096 };
enum { ACT_TILE = ROWS * TILE, WEIGHT_TILE = TILE * TILE, RESULT_BYTES = ROWS * TILE * 4 };
enum { LO_AT = 0, HI_AT = LO_AT + MAX_K / TILE * ACT_TILE, WEIGHT_AT = HI_AT + MAX_K / TILE * ACT_TILE,
       RESULT_AT = WEIGHT_AT + MAX_K / TILE * WEIGHT_TILE, CONFIG_AT = RESULT_AT + 2 * RESULT_BYTES };
enum { ACT_LOAD, WEIGHT_LOAD, MATMUL, READBACK, MERGE, STAGES };
#ifndef FXP_PROBE_REPS
#define FXP_PROBE_REPS 5
#endif
enum { REPS = FXP_PROBE_REPS, PARTS = 4, STACK = 8192 };

static uint8_t *vtcm;
static FILE *report;
#define SAY(...) do { fprintf(report, __VA_ARGS__); fflush(report); } while (0)

// ---- HVX 对照臂：与 fixed_attention.c 相同的乘加，四线程按头分配 ----
static struct {
    int kind, len, quit;  // 0 打分，1 取值，2 投影
    const int8_t *w;      // 投影：[n][k] 权重，x 为中心化激活（u − 32768），sum 为 [n] 的 INT64
    const int16_t *x;
    int64_t *sum;
    int n, k;
    const uint8_t *k8, *v8;
    const int32_t *k_sums;  // [group][CAP]
    const int16_t *qc;      // [HEADS][64] 中心化
    const uint16_t *p;      // [HEADS][CAP]
    int64_t *score;         // [HEADS][CAP]
    uint32_t *product, *column;  // [HEADS][64]
} job;
static struct worker {
    uint8_t stack[STACK] __attribute__((aligned(128)));
    int16_t q[HEAD] __attribute__((aligned(128)));
    uint8_t lo[MAX_K] __attribute__((aligned(128)));  // 投影点积的暂存
    int8_t hi[MAX_K] __attribute__((aligned(128)));
    qurt_sem_t start, done;
    qurt_thread_t id;
    int part;
} workers[PARTS];

static inline int32_t sum_words(HVX_Vector v) {
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 4));
    return Q6_R_vextract_VR(v, 0);
}

static void hvx_score_head(struct worker *me, int head) {
    const int group = head / GROUP;
    const uint8_t *k = job.k8 + (size_t)group * CAP * HEAD;
    const int32_t *sums = job.k_sums + (size_t)group * CAP;
    memcpy(me->q, job.qc + head * HEAD, sizeof(me->q));
    const HVX_Vector query = *(const HVX_Vector *)me->q;
    int64_t *out = job.score + (size_t)head * CAP;
    for (int j = 0; j < job.len; j += 2) {
        const HVX_VectorPair rows = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)(k + (size_t)j * HEAD));
        out[j] = sum_words(Q6_Vw_vdmpy_VhVh_sat(Q6_V_lo_W(rows), query)) + (int64_t)32768 * sums[j];
        if (j + 1 < job.len)
            out[j + 1] = sum_words(Q6_Vw_vdmpy_VhVh_sat(Q6_V_hi_W(rows), query)) + (int64_t)32768 * sums[j + 1];
    }
}

static void hvx_gather_head(int head) {
    const int group = head / GROUP;
    const uint8_t *v = job.v8 + (size_t)group * CAP * HEAD;
    const uint16_t *p = job.p + (size_t)head * CAP;
    uint32_t product[HEAD] __attribute__((aligned(128))), column[HEAD] __attribute__((aligned(128)));
    HVX_VectorPair total = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero()), plain = total;
    for (int j = 0; j < job.len; j += 2) {
        const HVX_VectorPair rows = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)(v + (size_t)j * HEAD));
        const HVX_Vector one = Q6_V_lo_W(rows), two = Q6_V_hi_W(rows);
        total = Q6_Wuw_vmpyacc_WuwVuhRuh(total, one, (uint32_t)p[j] * 0x00010001u);
        plain = Q6_Wuw_vmpyacc_WuwVuhRuh(plain, one, 0x00010001u);
        if (j + 1 < job.len) {
            total = Q6_Wuw_vmpyacc_WuwVuhRuh(total, two, (uint32_t)p[j + 1] * 0x00010001u);
            plain = Q6_Wuw_vmpyacc_WuwVuhRuh(plain, two, 0x00010001u);
        }
    }
    HVX_VectorPair ordered = Q6_W_vshuff_VVR(Q6_V_hi_W(total), Q6_V_lo_W(total), -4);
    *(HVX_Vector *)product = Q6_V_lo_W(ordered);
    *(HVX_Vector *)(product + 32) = Q6_V_hi_W(ordered);
    ordered = Q6_W_vshuff_VVR(Q6_V_hi_W(plain), Q6_V_lo_W(plain), -4);
    *(HVX_Vector *)column = Q6_V_lo_W(ordered);
    *(HVX_Vector *)(column + 32) = Q6_V_hi_W(ordered);
    memcpy(job.product + (size_t)head * HEAD, product, sizeof(product));
    memcpy(job.column + (size_t)head * HEAD, column, sizeof(column));
}

// 与 fixed_project.c 相同的切分：按输出行分四段，每段一次 decoder_linear_dot。
static void hvx_project_part(struct worker *me) {
    const int count = job.n / PARTS, first = me->part * count;
    decoder_linear_dot(job.w + (size_t)first * job.k, job.x, job.k, count, me->lo, me->hi, job.sum + first, 0, 0,
                       job.w + (size_t)job.n * job.k);
}

static void hvx_part(struct worker *me) {
    if (job.kind == 2) {
        hvx_project_part(me);
        return;
    }
    for (int head = me->part; head < HEADS; head += PARTS) {
        if (job.kind)
            hvx_gather_head(head);
        else
            hvx_score_head(me, head);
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

static void hvx_four(int kind) {
    job.kind = kind;
    for (int i = 1; i < PARTS; ++i)
        qurt_sem_up(&workers[i].start);
    hvx_part(&workers[0]);
    for (int i = 1; i < PARTS; ++i)
        qurt_sem_down(&workers[i].done);
}

static void hvx_one(int kind) {
    if (kind == 2) {
        decoder_linear_dot(job.w, job.x, job.k, job.n, workers[0].lo, workers[0].hi, job.sum, 0, 0,
                           job.w + (size_t)job.n * job.k);
        return;
    }
    for (int head = 0; head < HEADS; ++head) {
        if (kind)
            hvx_gather_head(head);
        else
            hvx_score_head(&workers[0], head);
    }
}

// ---- HMX 臂 ----
static void copy_vectors(void *to, const void *from, int bytes) {
    for (int i = 0; i < bytes / 128; ++i)
        ((HVX_Vector *)to)[i] = ((const HVX_Vector *)from)[i];
}

static void store_rows(uint8_t *to, const HVX_Vector v[4]) {
    const HVX_VectorPair ab = Q6_W_vshuff_VVR(v[1], v[0], 32), cd = Q6_W_vshuff_VVR(v[3], v[2], 32);
    const HVX_VectorPair even = Q6_W_vshuff_VVR(Q6_V_lo_W(cd), Q6_V_lo_W(ab), 64);
    const HVX_VectorPair odd = Q6_W_vshuff_VVR(Q6_V_hi_W(cd), Q6_V_hi_W(ab), 64);
    *(HVX_Vector *)(to) = Q6_V_lo_W(even);
    *(HVX_Vector *)(to + ACT_TILE) = Q6_V_lo_W(odd);
    *(HVX_Vector *)(to + 2 * ACT_TILE) = Q6_V_hi_W(even);
    *(HVX_Vector *)(to + 3 * ACT_TILE) = Q6_V_hi_W(odd);
}

// aq 是中心化后的 int16（u - 32768）：lo = u & 255，hu = u >> 8。k 为 128 的倍数。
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

// 32 个输出：S = L + 256·H + bias，32 位回绕算术。
static void merge_row(const HVX_Vector *low, const HVX_Vector *high, HVX_Vector bias, int32_t *s) {
#ifdef FXP_PROBE_MUT
    (void)bias;
    *(HVX_Vector *)s = Q6_Vw_vadd_VwVw(*low, Q6_Vw_vasl_VwR(*high, 8));
#else
    *(HVX_Vector *)s = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(*low, Q6_Vw_vasl_VwR(*high, 8)), bias);
#endif
}

#define MARK(stage) do { now = HAP_perf_get_qtimer_count(); ticks[stage] += now - at; at = now; } while (0)

// 一个 KV 头的 7 个 Q 头。wh 按 (key tile, 维 tile) 排布，每个 key tile 两块；bias[r] = 128·Σu。
static int hmx_score(const uint8_t *wh, const int16_t *qc /* [7][128] */, const int32_t *total, int lpad, int32_t *out,
                     uint64_t *ticks) {
    const int chunk = 2 * WEIGHT_TILE;
    int rc = 0;
    uint64_t at = HAP_perf_get_qtimer_count(), now;
    load_activation(qc, 128, GROUP);
    MARK(ACT_LOAD);
    for (int c = 0; !rc && c < lpad / TILE; ++c) {
        if (c + 1 < lpad / TILE)
            decoder_linear_prefetch(wh + (size_t)(c + 1) * chunk, chunk);
        copy_vectors(vtcm + WEIGHT_AT, wh + (size_t)c * chunk, chunk);
        MARK(WEIGHT_LOAD);
        for (int plane = 0; !rc && plane < 2; ++plane) {
            const int act = plane ? HI_AT : LO_AT;
            hexkl_micro_hmx_acc_clear_int32();
            for (int g = 0; !rc && g < 2; ++g)
                rc = hexkl_micro_hmx_mm_u8i8(vtcm, act + g * ACT_TILE, WEIGHT_AT + g * WEIGHT_TILE);
            MARK(MATMUL);
            if (!rc)
                rc = hexkl_micro_hmx_acc_read_int32(vtcm, CONFIG_AT, RESULT_AT + plane * RESULT_BYTES);
            MARK(READBACK);
        }
        for (int row = 0; !rc && row < GROUP; ++row)
            merge_row((const HVX_Vector *)(vtcm + RESULT_AT) + row,
                      (const HVX_Vector *)(vtcm + RESULT_AT + RESULT_BYTES) + row, Q6_V_vsplat_R(128 * total[row]),
                      out + (size_t)row * lpad + c * TILE);
        MARK(MERGE);
    }
    return rc;
}

// wh 按 (n tile, K tile) 排布，n = 64（两个 tile），K = lpad。out 为 [7][64]。
static int hmx_value(const uint8_t *wh, const int16_t *pc /* [7][lpad] */, const int32_t *total, int lpad, uint32_t *out,
                     uint64_t *ticks) {
    const int chunk = lpad / TILE * WEIGHT_TILE;
    int rc = 0;
    uint64_t at = HAP_perf_get_qtimer_count(), now;
    load_activation(pc, lpad, GROUP);
    MARK(ACT_LOAD);
    for (int c = 0; !rc && c < HEAD / TILE; ++c) {
        if (c + 1 < HEAD / TILE)
            decoder_linear_prefetch(wh + (size_t)(c + 1) * chunk, chunk);
        copy_vectors(vtcm + WEIGHT_AT, wh + (size_t)c * chunk, chunk);
        MARK(WEIGHT_LOAD);
        for (int plane = 0; !rc && plane < 2; ++plane) {
            const int act = plane ? HI_AT : LO_AT;
            hexkl_micro_hmx_acc_clear_int32();
            for (int g = 0; !rc && g < lpad / TILE; ++g)
                rc = hexkl_micro_hmx_mm_u8i8(vtcm, act + g * ACT_TILE, WEIGHT_AT + g * WEIGHT_TILE);
            MARK(MATMUL);
            if (!rc)
                rc = hexkl_micro_hmx_acc_read_int32(vtcm, CONFIG_AT, RESULT_AT + plane * RESULT_BYTES);
            MARK(READBACK);
        }
        for (int row = 0; !rc && row < GROUP; ++row)
            merge_row((const HVX_Vector *)(vtcm + RESULT_AT) + row,
                      (const HVX_Vector *)(vtcm + RESULT_AT + RESULT_BYTES) + row, Q6_V_vsplat_R(128 * total[row]),
                      (int32_t *)out + (size_t)row * HEAD + c * TILE);
        MARK(MERGE);
    }
    return rc;
}

// ---- 投影（T = 1）----
// 权重是有符号 int8，直接喂 HMX；激活 u = lo + 256·hi 拆两个 u8 平面，所以 Σw·u = L + 256·H，没有修正项。
// 和最大 4864·127·65535 ≈ 4.05e10 超出 INT32，在 HVX 里合并成 INT64（低字、高字带进位）。
static void merge_wide(const HVX_Vector *low, const HVX_Vector *high, int64_t *s) {
    const HVX_Vector l = *low, h = *high;
#ifdef FXP_PROBE_MUT
    const HVX_Vector shifted = Q6_Vw_vasl_VwR(h, 7);  // 故意移错位
#else
    const HVX_Vector shifted = Q6_Vw_vasl_VwR(h, 8);
#endif
    const HVX_Vector sum = Q6_Vw_vadd_VwVw(l, shifted);
    HVX_Vector top = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(l, 31), Q6_Vw_vasr_VwR(h, 24));
    top = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VuwVuw(shifted, sum), top, Q6_V_vsplat_R(1));
    const HVX_VectorPair out = Q6_W_vshuff_VVR(top, sum, -4);
    ((HVX_Vector *)s)[0] = Q6_V_lo_W(out);
    ((HVX_Vector *)s)[1] = Q6_V_hi_W(out);
}

// wh 按 (输出 tile, K tile) 排布；x 为中心化激活，只有 1 个 token；n 为 32 的倍数，k 为 128 的倍数。
static int hmx_project(const uint8_t *wh, const int16_t *x, int k, int n, int64_t *sum, uint64_t *ticks) {
    const int chunk = k / TILE * WEIGHT_TILE;
    int rc = 0;
    uint64_t at = HAP_perf_get_qtimer_count(), now;
    load_activation(x, k, 1);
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
        if (!rc)
            merge_wide((const HVX_Vector *)(vtcm + RESULT_AT), (const HVX_Vector *)(vtcm + RESULT_AT + RESULT_BYTES),
                       sum + c * TILE);
        MARK(MERGE);
    }
    return rc;
}

// ---- 计时与数据 ----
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
        SAY("FXP_PROBE out of memory\n");
        exit(2);
    }
    memset(p, 0, bytes);
    return p;
}

static uint32_t state = 0x2545F491;
static uint32_t random_u32(void) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static int run_case(const char *name, int len, int extreme) {
    const int lpad = (len + 127) / 128 * 128;
    uint8_t *k8 = aligned((size_t)GROUPS * CAP * HEAD), *v8 = aligned((size_t)GROUPS * CAP * HEAD);
    int32_t *k_sums = aligned((size_t)GROUPS * CAP * 4);
    uint16_t *qu = aligned((size_t)HEADS * HEAD * 2), *p = aligned((size_t)HEADS * CAP * 2);
    int16_t *qc = aligned((size_t)HEADS * HEAD * 2);
    int16_t *q_hmx = aligned((size_t)HEADS * GROUP * 128 * 2), *p_hmx = aligned((size_t)HEADS * GROUP * lpad * 2);
    int32_t *q_total = aligned(HEADS * 4), *p_total = aligned(HEADS * 4);
    int64_t *score_hvx = aligned((size_t)HEADS * CAP * 8);
    int32_t *score_hmx = aligned((size_t)GROUPS * GROUP * lpad * 4);
    uint32_t *prod_hvx = aligned(HEADS * HEAD * 4), *col_hvx = aligned(HEADS * HEAD * 4);
    uint32_t *prod_hmx = aligned(HEADS * HEAD * 4);
    int8_t *wt = aligned((size_t)lpad * HEAD);
    uint8_t *wh_k[GROUPS], *wh_v[GROUPS];

    for (size_t x = 0; x < (size_t)GROUPS * CAP * HEAD; ++x) {
        k8[x] = extreme ? ((x / HEAD) & 1 ? 0 : 255) : (uint8_t)random_u32();
        v8[x] = extreme ? ((x / HEAD) & 1 ? 0 : 255) : (uint8_t)random_u32();
    }
    for (int g = 0; g < GROUPS; ++g)
        for (int j = 0; j < CAP; ++j) {
            int32_t s = 0;
            for (int i = 0; i < HEAD; ++i)
                s += k8[((size_t)g * CAP + j) * HEAD + i];
            k_sums[g * CAP + j] = s;
        }
    for (int h = 0; h < HEADS; ++h) {
        int32_t qt = 0;
        for (int i = 0; i < HEAD; ++i) {
            const uint16_t u = extreme ? 65535 : (uint16_t)random_u32();
            qu[h * HEAD + i] = u;
            qc[h * HEAD + i] = (int16_t)((int32_t)u - 32768);
            qt += u;
        }
        q_total[h] = qt;
        // 概率：总和约为 65535，与既有 uint32 实现的前提一致。极值用例把全部概率放在 V = 255 的偶数行。
        uint32_t sum = 0, pt = 0;
        for (int j = 0; j < len; ++j) {
            const uint32_t weight = extreme ? (j & 1 ? 0 : 1) : (random_u32() & 0xffff);
            p[(size_t)h * CAP + j] = (uint16_t)weight;  // 暂存权重，下面归一化
            sum += weight;
        }
        for (int j = 0; j < len; ++j) {
            const uint32_t v = sum ? (uint32_t)((uint64_t)p[(size_t)h * CAP + j] * 65535 / sum) : 0;
            p[(size_t)h * CAP + j] = (uint16_t)v;
            pt += v;
        }
        p_total[h] = (int32_t)pt;
    }
    // HMX 激活：每个 KV 头的 7 行，打分 K=128（后 64 维为零，对应 u = 32768 的中心化值 0 不影响：不被读取），
    // 取值 K=lpad，超出 len 的概率为零（中心化后为 -32768）。
    for (int h = 0; h < HEADS; ++h) {
        const int g = h / GROUP, r = h % GROUP;
        int16_t *dq = q_hmx + ((size_t)g * GROUP + r) * 128;
        for (int i = 0; i < 128; ++i)
            dq[i] = i < HEAD ? qc[h * HEAD + i] : (int16_t)-32768;
        int16_t *dp = p_hmx + ((size_t)g * GROUP + r) * lpad;
        for (int j = 0; j < lpad; ++j)
            dp[j] = j < len ? (int16_t)((int32_t)p[(size_t)h * CAP + j] - 32768) : (int16_t)-32768;
    }

    SAY("BEGIN %s L=%d\n", name, len);
    // 权重 tile 排布（计时外）。
    for (int g = 0; g < GROUPS; ++g) {
        wh_k[g] = aligned((size_t)lpad * HEAD);
        wh_v[g] = aligned((size_t)lpad * HEAD);
        for (int i = 0; i < HEAD; ++i)
            for (int j = 0; j < lpad; ++j)
                wt[(size_t)i * lpad + j] = j < len ? (int8_t)(k8[((size_t)g * CAP + j) * HEAD + i] - 128) : 0;
        for (int c = 0; c < lpad / TILE; ++c)
            for (int d = 0; d < 2; ++d)
                if (hexkl_micro_hmx_rm_to_wh_i8(wh_k[g], ((size_t)c * 2 + d) * WEIGHT_TILE, wt, d, c, lpad))
                    return 1;
        for (int j = 0; j < lpad; ++j)
            for (int i = 0; i < HEAD; ++i)
                wt[(size_t)j * HEAD + i] = j < len ? (int8_t)(v8[((size_t)g * CAP + j) * HEAD + i] - 128) : 0;
        for (int c = 0; c < HEAD / TILE; ++c)
            for (int d = 0; d < lpad / TILE; ++d)
                if (hexkl_micro_hmx_rm_to_wh_i8(wh_v[g], ((size_t)c * (lpad / TILE) + d) * WEIGHT_TILE, wt, d, c, HEAD))
                    return 1;
    }

    job.len = len;
    job.k8 = k8;
    job.v8 = v8;
    job.k_sums = k_sums;
    job.qc = qc;
    job.p = p;
    job.score = score_hvx;
    job.product = prod_hvx;
    job.column = col_hvx;

    uint64_t s_stage[STAGES][REPS], v_stage[STAGES][REPS], s_tot[REPS], v_tot[REPS];
    uint64_t s1[REPS], s4[REPS], g1[REPS], g4[REPS];
    int rc = 0;
    for (int pass = 0; !rc && pass <= REPS; ++pass) {
        uint64_t st[STAGES] = {0}, vt[STAGES] = {0};
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        for (int g = 0; !rc && g < GROUPS; ++g)
            rc = hmx_score(wh_k[g], q_hmx + (size_t)g * GROUP * 128, q_total + g * GROUP, lpad,
                           score_hmx + (size_t)g * GROUP * lpad, st);
        const uint64_t t1 = HAP_perf_get_qtimer_count();
        for (int g = 0; !rc && g < GROUPS; ++g)
            rc = hmx_value(wh_v[g], p_hmx + (size_t)g * GROUP * lpad, p_total + g * GROUP, lpad,
                           prod_hmx + (size_t)g * GROUP * HEAD, vt);
        const uint64_t t2 = HAP_perf_get_qtimer_count();
        hvx_one(0);
        const uint64_t t3 = HAP_perf_get_qtimer_count();
        hvx_four(0);
        const uint64_t t4 = HAP_perf_get_qtimer_count();
        hvx_one(1);
        const uint64_t t5 = HAP_perf_get_qtimer_count();
        hvx_four(1);
        const uint64_t t6 = HAP_perf_get_qtimer_count();
        if (pass) {
            for (int i = 0; i < STAGES; ++i) {
                s_stage[i][pass - 1] = st[i];
                v_stage[i][pass - 1] = vt[i];
            }
            s_tot[pass - 1] = t1 - t0;
            v_tot[pass - 1] = t2 - t1;
            s1[pass - 1] = t3 - t2;
            s4[pass - 1] = t4 - t3;
            g1[pass - 1] = t5 - t4;
            g4[pass - 1] = t6 - t5;
        }
    }

    long bad_score_hmx = 0, bad_score_hvx = 0, bad_value_hmx = 0, bad_value_hvx = 0, bad_column = 0;
    for (int h = 0; h < HEADS; ++h) {
        const int g = h / GROUP, r = h % GROUP;
        for (int j = 0; j < len; ++j) {
            int64_t want = 0;
            for (int i = 0; i < HEAD; ++i)
                want += (int64_t)k8[((size_t)g * CAP + j) * HEAD + i] * qu[h * HEAD + i];
            bad_score_hvx += score_hvx[(size_t)h * CAP + j] != want;
            bad_score_hmx += (int64_t)score_hmx[((size_t)g * GROUP + r) * lpad + j] != want;
        }
        for (int i = 0; i < HEAD; ++i) {
            uint64_t want = 0, col = 0;
            for (int j = 0; j < len; ++j) {
                want += (uint64_t)v8[((size_t)g * CAP + j) * HEAD + i] * p[(size_t)h * CAP + j];
                col += v8[((size_t)g * CAP + j) * HEAD + i];
            }
            bad_value_hvx += prod_hvx[h * HEAD + i] != (uint32_t)want;
            bad_value_hmx += prod_hmx[h * HEAD + i] != (uint32_t)want;
            bad_column += col_hvx[h * HEAD + i] != (uint32_t)col;
        }
    }

    if (!rc) {
        uint64_t ms[STAGES], mv[STAGES];
        for (int i = 0; i < STAGES; ++i) {
            ms[i] = median(s_stage[i]);
            mv[i] = median(v_stage[i]);
        }
        SAY("CASE %s L=%d score_hmx_bad=%ld score_hvx_bad=%ld value_hmx_bad=%ld value_hvx_bad=%ld column_bad=%ld "
            "us score_hmx=%.1f (act=%.1f weight=%.1f matmul=%.1f readback=%.1f merge=%.1f) score_hvx1=%.1f score_hvx4=%.1f "
            "value_hmx=%.1f (act=%.1f weight=%.1f matmul=%.1f readback=%.1f merge=%.1f) value_hvx1=%.1f value_hvx4=%.1f\n",
            name, len, bad_score_hmx, bad_score_hvx, bad_value_hmx, bad_value_hvx, bad_column, us(median(s_tot)),
            us(ms[ACT_LOAD]), us(ms[WEIGHT_LOAD]), us(ms[MATMUL]), us(ms[READBACK]), us(ms[MERGE]), us(median(s1)),
            us(median(s4)), us(median(v_tot)), us(mv[ACT_LOAD]), us(mv[WEIGHT_LOAD]), us(mv[MATMUL]), us(mv[READBACK]),
            us(mv[MERGE]), us(median(g1)), us(median(g4)));
    } else {
        SAY("CASE %s L=%d rc=%d\n", name, len, rc);
    }
    for (int g = 0; g < GROUPS; ++g) {
        free(wh_k[g]);
        free(wh_v[g]);
    }
    free(k8); free(v8); free(k_sums); free(qu); free(p); free(qc); free(q_hmx); free(p_hmx); free(q_total);
    free(p_total); free(score_hvx); free(score_hmx); free(prod_hvx); free(col_hvx); free(prod_hmx); free(wt);
    return rc || bad_score_hmx || bad_score_hvx || bad_value_hmx || bad_value_hvx || bad_column;
}

// 固定路线投影：n 行、宽 k，1 个 token 的 U16 激活。HVX 臂复制 fixed_project.c（四段各一次
// decoder_linear_dot，再加 32768·row_sum），HMX 臂直接算 Σw·u；两者都与标量 INT64 核对。
static int run_projection(const char *name, int n, int k, int extreme) {
    int8_t *w = aligned((size_t)n * k), *wt = aligned((size_t)n * k);
    uint8_t *wh = aligned((size_t)n * k);
    uint16_t *u = aligned((size_t)k * 2);
    int16_t *x = aligned((size_t)k * 2);
    int64_t *row_sum = aligned((size_t)n * 8), *hvx = aligned((size_t)n * 8), *four = aligned((size_t)n * 8);
    int64_t *hmx = aligned((size_t)n * 8);

    for (int i = 0; i < n; ++i)
        for (int j = 0; j < k; ++j) {
            const int8_t v = extreme ? (i & 1 ? -127 : 127) : (int8_t)((int)(random_u32() % 255) - 127);
            w[(size_t)i * k + j] = v;
            wt[(size_t)j * n + i] = v;
            row_sum[i] += v;
        }
    for (int j = 0; j < k; ++j) {
        u[j] = extreme ? 65535 : (uint16_t)random_u32();
        x[j] = (int16_t)((int32_t)u[j] - 32768);
    }
    SAY("BEGIN %s N=%d K=%d T=1\n", name, n, k);
    for (int c = 0; c < n / TILE; ++c)
        for (int g = 0; g < k / TILE; ++g)
            if (hexkl_micro_hmx_rm_to_wh_i8(wh, ((size_t)c * (k / TILE) + g) * WEIGHT_TILE, wt, g, c, n))
                return 1;
    job.w = w;
    job.x = x;
    job.n = n;
    job.k = k;

    uint64_t stage[STAGES][REPS], total[REPS], one[REPS], par[REPS];
    int rc = 0;
    for (int pass = 0; !rc && pass <= REPS; ++pass) {
        uint64_t ticks[STAGES] = {0};
        memset(hmx, 0xa5, (size_t)n * 8);
        memset(hvx, 0xa5, (size_t)n * 8);
        memset(four, 0xa5, (size_t)n * 8);
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        rc = hmx_project(wh, x, k, n, hmx, ticks);
        const uint64_t t1 = HAP_perf_get_qtimer_count();
        job.sum = hvx;
        hvx_one(2);
        const uint64_t t2 = HAP_perf_get_qtimer_count();
        job.sum = four;
        hvx_four(2);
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
    for (int i = 0; i < n; ++i) {
        int64_t want = 0;
        for (int j = 0; j < k; ++j)
            want += (int64_t)w[(size_t)i * k + j] * u[j];
        bad_hmx += hmx[i] != want;
        bad_hvx += hvx[i] + (int64_t)32768 * row_sum[i] != want;  // 与 fixed_project.c 相同的还原
        bad_four += four[i] + (int64_t)32768 * row_sum[i] != want;
    }
    if (!rc) {
        uint64_t m[STAGES];
        for (int i = 0; i < STAGES; ++i)
            m[i] = median(stage[i]);
        SAY("CASE proj_%s N=%d K=%d T=1 hmx_bad=%ld hvx_bad=%ld hvx4_bad=%ld us hmx=%.1f (act=%.1f weight=%.1f "
            "matmul=%.1f readback=%.1f merge=%.1f) hvx1=%.1f hvx4=%.1f\n",
            name, n, k, bad_hmx, bad_hvx, bad_four, us(median(total)), us(m[ACT_LOAD]), us(m[WEIGHT_LOAD]),
            us(m[MATMUL]), us(m[READBACK]), us(m[MERGE]), us(median(one)), us(median(par)));
    } else {
        SAY("CASE proj_%s N=%d K=%d T=1 rc=%d\n", name, n, k, rc);
    }
    free(w); free(wt); free(wh); free(u); free(x); free(row_sum); free(hvx); free(four); free(hmx);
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
    static const struct { const char *name; int len, extreme; } list[] = {
        {"short", 33, 0}, {"mid", 512, 0}, {"long", 4000, 0}, {"max", 4096, 0}, {"extreme_mid", 512, 1}, {"extreme_long", 4096, 1}};
    for (int i = 0; !rc && i < 6; ++i, ++cases)
        failed += run_case(list[i].name, list[i].len, list[i].extreme);
    // 固定路线七个投影的形状（q/o、k/v、gate/up、down），再加两个把 INT64 合并推到两端的极值用例。
    static const struct { const char *name; int n, k, extreme; } shapes[] = {
        {"k_v", 128, 896, 0}, {"q_o", 896, 896, 0}, {"gate_up", 4864, 896, 0}, {"down", 896, 4864, 0},
        {"extreme_down", 896, 4864, 1}, {"extreme_k_v", 128, 896, 1}};
    for (int i = 0; !rc && i < 6; ++i, ++cases)
        failed += run_projection(shapes[i].name, shapes[i].n, shapes[i].k, shapes[i].extreme);
    const int unlock = hexkl_micro_hmx_unlock();
    pool_stop();
    SAY("FXP_PROBE cases=%d failed=%d setup=%d unlock=%d\n", cases, failed, rc, unlock);
    if (report != stdout)
        fclose(report);
    return rc || failed || unlock;
}
