#include <hexagon_types.h>
#include <hexkl_micro.h>
#include <hvx_hexagon_protos.h>
#include <HAP_perf.h>
#include <math.h>
#include <qurt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kernels.h"
#include "linear_hmx.h"
#include "swiglu_hvx.h"

enum {
    ROWS = DECODER_HMX_ROWS,
    WIDTH = 4864,
    K = 896,
    TILE = 32,
    WORKERS = 4,
    WORKER_ROWS = ROWS / WORKERS,
    WORKER_VALUES = WORKER_ROWS * TILE,
    ACT_TILE = ROWS * TILE,
    WEIGHT_TILE = TILE * TILE,
    RESULT_BYTES = ROWS * TILE * 4,
    LO_AT = 0,
    HI_AT = LO_AT + DECODER_HMX_MAX_K / TILE * ACT_TILE,
    WEIGHT_AT = HI_AT + DECODER_HMX_MAX_K / TILE * ACT_TILE,
    RESULT_AT = WEIGHT_AT + DECODER_HMX_MAX_K / TILE * WEIGHT_TILE,
    CONFIG_AT = RESULT_AT + 2 * RESULT_BYTES,
    OPS = 2,
    REPS = 3
};

enum { GATE_OP, UP_OP };
enum { STAGED, TILE_FUSED, TILE_FUSED_QHMATH, ARMS };

struct timing {
    uint64_t wall;
    uint64_t projection;
    uint64_t ffn;
};

struct projection {
    int8_t *weights;
    int32_t *weight_sum;
    uint8_t *packed;
};

static uint8_t *vtcm;
static struct projection projections[OPS];
static int16_t *activation;
static int64_t *gate_sums;
static int64_t *up_sums;
static float *gate_scale;
static float *up_scale;
static float *staged_gate;
static float *staged_up;
static float *staged_z;
static float *fused_z;
static float *qhmath_z;
static int16_t *staged_aq;
static int16_t *fused_aq;
static int16_t *qhmath_aq;
static float staged_scale[ROWS];
static float fused_scale[ROWS];
static float qhmath_scale[ROWS];
static uint32_t staged_amax[ROWS];
static uint32_t fused_amax[ROWS];
static uint32_t qhmath_amax[ROWS];
static int64_t tile_sums64[ROWS * TILE] __attribute__((aligned(128)));
static int32_t tile_gate_sums[ROWS * TILE] __attribute__((aligned(128)));
static int32_t tile_up_sums[ROWS * TILE] __attribute__((aligned(128)));
static float tile_gate[TILE] __attribute__((aligned(128)));
static float tile_up[TILE] __attribute__((aligned(128)));
static float worker_gate[ROWS * TILE] __attribute__((aligned(128)));
static float worker_up[ROWS * TILE] __attribute__((aligned(128)));
static float worker_scratch[WORKERS][WORKER_VALUES] __attribute__((aligned(128)));
static const float activation_scale = 0.0025f;

struct qhmath_job {
    int output_tile;
    int status[WORKERS];
};

struct qhmath_worker {
    qurt_sem_t start, done;
    qurt_thread_t id;
    void *stack;
    int part;
    struct qhmath_job *job;
};

static struct qhmath_worker *qhmath_workers[WORKERS - 1];
static int qhmath_worker_count;

static void *aligned_zero(size_t bytes) {
    void *p = memalign(2048, bytes);
    if (p) memset(p, 0, bytes);
    return p;
}

static void fail(const char *what) {
    fprintf(stderr, "HMX_FFN_PROBE error=%s\n", what);
}

static int allocate_data(void) {
    const size_t elements = (size_t)ROWS * WIDTH;
    const size_t matrix_elements = (size_t)WIDTH * K;
    activation = aligned_zero(elements * sizeof(*activation));
    gate_sums = aligned_zero(elements * sizeof(*gate_sums));
    up_sums = aligned_zero(elements * sizeof(*up_sums));
    gate_scale = aligned_zero(WIDTH * sizeof(*gate_scale));
    up_scale = aligned_zero(WIDTH * sizeof(*up_scale));
    staged_gate = aligned_zero(elements * sizeof(*staged_gate));
    staged_up = aligned_zero(elements * sizeof(*staged_up));
    staged_z = aligned_zero(elements * sizeof(*staged_z));
    fused_z = aligned_zero(elements * sizeof(*fused_z));
    qhmath_z = aligned_zero(elements * sizeof(*qhmath_z));
    staged_aq = aligned_zero(elements * sizeof(*staged_aq));
    fused_aq = aligned_zero(elements * sizeof(*fused_aq));
    qhmath_aq = aligned_zero(elements * sizeof(*qhmath_aq));
    for (int op = 0; op < OPS; ++op) {
        projections[op].weights = aligned_zero(matrix_elements);
        projections[op].weight_sum = aligned_zero(WIDTH * sizeof(int32_t));
        projections[op].packed = aligned_zero(matrix_elements);
    }
    if (!activation || !gate_sums || !up_sums || !gate_scale || !up_scale ||
        !staged_gate || !staged_up || !staged_z || !fused_z || !qhmath_z ||
        !staged_aq || !fused_aq || !qhmath_aq || !projections[GATE_OP].weights || !projections[UP_OP].weights ||
        !projections[GATE_OP].weight_sum || !projections[UP_OP].weight_sum ||
        !projections[GATE_OP].packed || !projections[UP_OP].packed)
        return -1;
    return 0;
}

static int prepare_weights(int op) {
    int8_t *column = aligned_zero((size_t)K * TILE);
    if (!column) return -1;
    int8_t *weights = projections[op].weights;
    int32_t *weight_sum = projections[op].weight_sum;
    uint8_t *packed = projections[op].packed;
    for (int n = 0; n < WIDTH; ++n) {
        int32_t sum = 0;
        for (int k = 0; k < K; ++k) {
            const unsigned seed = op == GATE_OP ? 71u : 173u;
            const int8_t value = (int8_t)((int)((n * 17u + (unsigned)k * 13u + seed) % 15u) - 7);
            weights[(size_t)n * K + k] = value;
            sum += value;
        }
        weight_sum[n] = sum;
    }
    const size_t chunk = (size_t)K / TILE * WEIGHT_TILE;
    int rc = 0;
    for (int c = 0; !rc && c < WIDTH / TILE; ++c) {
        for (int n = 0; n < TILE; ++n)
            for (int k = 0; k < K; ++k)
                column[(size_t)k * TILE + n] = weights[(size_t)(c * TILE + n) * K + k];
        for (int g = 0; !rc && g < K / TILE; ++g)
            rc = hexkl_micro_hmx_rm_to_wh_i8(
                packed, (size_t)c * chunk + (size_t)g * WEIGHT_TILE, column, g, 0, TILE);
    }
    free(column);
    return rc;
}

static void init_activation(void) {
    for (int t = 0; t < ROWS; ++t)
        for (int k = 0; k < K; ++k) {
            const uint32_t value = (uint32_t)t * 7919u + (uint32_t)k * 104729u + 1237u;
            activation[(size_t)t * K + k] = (int16_t)((int)(value % 65535u) - 32767);
        }
    for (int n = 0; n < WIDTH; ++n) {
        gate_scale[n] = 0.000025f + (float)(n % 17) * 0.0000007f;
        up_scale[n] = 0.000021f + (float)(n % 13) * 0.0000009f;
    }
}

static void copy_vectors(void *to, const void *from, int bytes) {
    for (int i = 0; i < bytes / 128; ++i)
        ((HVX_Vector *)to)[i] = ((const HVX_Vector *)from)[i];
}

static void store_rows(uint8_t *to, const HVX_Vector v[4]) {
    const HVX_VectorPair ab = Q6_W_vshuff_VVR(v[1], v[0], 32);
    const HVX_VectorPair cd = Q6_W_vshuff_VVR(v[3], v[2], 32);
    const HVX_VectorPair even = Q6_W_vshuff_VVR(Q6_V_lo_W(cd), Q6_V_lo_W(ab), 64);
    const HVX_VectorPair odd = Q6_W_vshuff_VVR(Q6_V_hi_W(cd), Q6_V_hi_W(ab), 64);
    *(HVX_Vector *)to = Q6_V_lo_W(even);
    *(HVX_Vector *)(to + ACT_TILE) = Q6_V_lo_W(odd);
    *(HVX_Vector *)(to + 2 * ACT_TILE) = Q6_V_hi_W(even);
    *(HVX_Vector *)(to + 3 * ACT_TILE) = Q6_V_hi_W(odd);
}

static void pack_activation(void) {
    const HVX_Vector mask = Q6_V_vsplat_R(0x00FF00FF);
    const HVX_Vector flip = Q6_V_vsplat_R((int)0x80808080u);
    for (int r = 0; r < ROWS; r += 4)
        for (int block = 0; block < K / 128; ++block) {
            HVX_Vector lo[4], hi[4];
            for (int j = 0; j < 4; ++j) {
                const HVX_Vector *a = (const HVX_Vector *)(activation + (size_t)(r + j) * K) + 2 * block;
                const HVX_Vector a0 = a[0], a1 = a[1];
                lo[j] = Q6_Vub_vpack_VhVh_sat(Q6_V_vand_VV(a1, mask), Q6_V_vand_VV(a0, mask));
                hi[j] = Q6_V_vxor_VV(
                    Q6_Vb_vpack_VhVh_sat(Q6_Vh_vasr_VhR(a1, 8), Q6_Vh_vasr_VhR(a0, 8)), flip);
            }
            const int at = 4 * block * ACT_TILE + r * TILE;
            store_rows(vtcm + LO_AT + at, lo);
            store_rows(vtcm + HI_AT + at, hi);
        }
}

static HVX_Vector merge_row(const HVX_Vector *low, const HVX_Vector *high,
                            HVX_Vector weight_sum, int64_t *sum64, int32_t *sum32) {
    const HVX_Vector l = *low;
    const HVX_Vector h = Q6_Vw_vsub_VwVw(*high, Q6_Vw_vasl_VwR(weight_sum, 7));
    const HVX_Vector shifted = Q6_Vw_vasl_VwR(h, 8);
    const HVX_Vector sum = Q6_Vw_vadd_VwVw(l, shifted);
    HVX_Vector top = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(l, 31), Q6_Vw_vasr_VwR(h, 24));
    top = Q6_Vw_condacc_QVwVw(Q6_Q_vcmp_gt_VuwVuw(shifted, sum), top, Q6_V_vsplat_R(1));
    const HVX_VectorPair out = Q6_W_vshuff_VVR(top, sum, -4);
    ((HVX_Vector *)sum64)[0] = Q6_V_lo_W(out);
    ((HVX_Vector *)sum64)[1] = Q6_V_hi_W(out);
    if (sum32) *(HVX_Vector *)sum32 = sum;
    return Q6_V_vmux_QVV(
        Q6_Q_vcmp_eq_VwVw(top, Q6_Vw_vasr_VwR(sum, 31)),
        Q6_V_vzero(), Q6_V_vsplat_R(1));
}

static int project_tile(int op, int output_tile, int64_t *out64, int32_t *out32, int stride) {
    const size_t chunk = (size_t)K / TILE * WEIGHT_TILE;
    const uint8_t *weights = projections[op].packed + (size_t)output_tile * chunk;
    copy_vectors(vtcm + WEIGHT_AT, weights, (int)chunk);
    int rc = 0;
    for (int plane = 0; !rc && plane < 2; ++plane) {
        const int act = plane ? HI_AT : LO_AT;
        hexkl_micro_hmx_acc_clear_int32();
        for (int g = 0; !rc && g < K / TILE; ++g)
            rc = hexkl_micro_hmx_mm_u8i8(vtcm, act + g * ACT_TILE,
                                         WEIGHT_AT + g * WEIGHT_TILE);
        if (!rc)
            rc = hexkl_micro_hmx_acc_read_int32(vtcm, CONFIG_AT, RESULT_AT + plane * RESULT_BYTES);
    }
    if (rc) return rc;

    HVX_Vector mismatch = Q6_V_vzero();
    const HVX_Vector sum_weight = *(const HVX_Vector *)(
        projections[op].weight_sum + output_tile * TILE);
    for (int row = 0; row < ROWS; ++row)
        mismatch = Q6_V_vor_VV(mismatch, merge_row(
            (const HVX_Vector *)(vtcm + RESULT_AT) + row,
            (const HVX_Vector *)(vtcm + RESULT_AT + RESULT_BYTES) + row,
            sum_weight, out64 + (size_t)row * stride,
            out32 ? out32 + (size_t)row * stride : NULL));
    int32_t lanes[32] __attribute__((aligned(128)));
    *(HVX_Vector *)lanes = mismatch;
    for (int i = 0; i < 32; ++i)
        if (lanes[i]) return -1;
    return 0;
}

static int project_all(int op, int64_t *out) {
    for (int c = 0; c < WIDTH / TILE; ++c)
        if (project_tile(op, c, out + c * TILE, NULL, WIDTH))
            return -1;
    return 0;
}

static int quantize_all(const float *z, int16_t *aq, uint32_t *amax, float *scale) {
    for (int t = 0; t < ROWS; ++t) {
        const float *row = z + (size_t)t * WIDTH;
        const uint32_t bits = decoder_quant_amax(row, WIDTH);
        if (bits == UINT32_MAX) return -1;
        amax[t] = bits;
        decoder_quantize_values_exact_hvx(row, bits, WIDTH, aq + (size_t)t * WIDTH, scale + t);
    }
    return 0;
}

static int run_staged(struct timing *timing) {
    const uint64_t wall_start = HAP_perf_get_qtimer_count();
    uint64_t projection_start = HAP_perf_get_qtimer_count();
    pack_activation();
    if (project_all(GATE_OP, gate_sums) || project_all(UP_OP, up_sums)) return -1;
    const uint64_t projection_end = HAP_perf_get_qtimer_count();
    uint64_t ffn_start = projection_end;
    for (int t = 0; t < ROWS; ++t) {
        const size_t row_at = (size_t)t * WIDTH;
        decoder_scale_output(gate_sums + row_at, gate_scale, activation_scale, WIDTH,
                             staged_gate + row_at);
        decoder_scale_output(up_sums + row_at, up_scale, activation_scale, WIDTH,
                             staged_up + row_at);
        for (int n = 0; n < WIDTH; ++n)
            staged_z[row_at + n] = staged_gate[row_at + n] /
                (1.0f + expf(-staged_gate[row_at + n])) * staged_up[row_at + n];
    }
    if (quantize_all(staged_z, staged_aq, staged_amax, staged_scale)) return -1;
    const uint64_t wall_end = HAP_perf_get_qtimer_count();
    timing->wall = wall_end - wall_start;
    timing->projection = projection_end - projection_start;
    timing->ffn = wall_end - ffn_start;
    return 0;
}

static int accumulate_amax(const float *values, uint32_t *amax) {
    for (int i = 0; i < TILE; ++i) {
        uint32_t bits;
        memcpy(&bits, values + i, sizeof(bits));
        bits &= 0x7fffffffu;
        if (bits >= 0x7f800000u) return -1;
        if (bits > *amax) *amax = bits;
    }
    return 0;
}

static int qhmath_run_part(struct qhmath_job *job, int part) {
    const int first_row = part * WORKER_ROWS;
    const int first = first_row * TILE;
    const int status = decoder_block_swiglu_hvx(
        worker_gate + first, worker_up + first, WORKER_VALUES,
        worker_scratch[part], WORKER_VALUES, 0, NULL);
    if (status) return status;

    for (int row = first_row; row < first_row + WORKER_ROWS; ++row) {
        const int local = row * TILE;
        const size_t output = (size_t)row * WIDTH + job->output_tile * TILE;
        memcpy(qhmath_z + output, worker_gate + local, TILE * sizeof(float));
        if (accumulate_amax(qhmath_z + output, qhmath_amax + row)) return -1;
    }
    return 0;
}

static void qhmath_worker_main(void *arg) {
    struct qhmath_worker *worker = arg;
    for (;;) {
        qurt_sem_down(&worker->start);
        if (!worker->job) break;
        worker->job->status[worker->part] = qhmath_run_part(worker->job, worker->part);
        qurt_sem_up(&worker->done);
    }
    qurt_thread_exit(0);
}

static void qhmath_pool_stop(void) {
    while (qhmath_worker_count) {
        struct qhmath_worker *worker = qhmath_workers[--qhmath_worker_count];
        int status;
        worker->job = NULL;
        qurt_sem_up(&worker->start);
        qurt_thread_join(worker->id, &status);
        qurt_sem_destroy(&worker->done);
        qurt_sem_destroy(&worker->start);
        free(worker->stack);
        free(worker);
        qhmath_workers[qhmath_worker_count] = NULL;
    }
}

static int qhmath_pool_start(void) {
    const int priority = qurt_thread_get_priority(qurt_thread_get_id());
    for (int part = 1; part < WORKERS; ++part) {
        struct qhmath_worker *worker = memalign(128, sizeof(*worker));
        void *stack = memalign(128, 8192);
        if (!worker || !stack) {
            free(stack);
            free(worker);
            qhmath_pool_stop();
            return -1;
        }
        memset(worker, 0, sizeof(*worker));
        worker->stack = stack;
        worker->part = part;
        qurt_sem_init_val(&worker->start, 0);
        qurt_sem_init_val(&worker->done, 0);
        qurt_thread_attr_t attr;
        char name[] = "ffn0";
        name[3] = (char)('0' + part);
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, name);
        qurt_thread_attr_set_detachstate(&attr, QURT_THREAD_ATTR_CREATE_JOINABLE);
        qurt_thread_attr_set_stack_size(&attr, 8192);
        qurt_thread_attr_set_stack_addr(&attr, stack);
        qurt_thread_attr_set_priority(&attr, priority);
        if (qurt_thread_create(&worker->id, &attr, qhmath_worker_main, worker)) {
            qurt_sem_destroy(&worker->done);
            qurt_sem_destroy(&worker->start);
            free(stack);
            free(worker);
            qhmath_pool_stop();
            return -1;
        }
        qhmath_workers[qhmath_worker_count++] = worker;
    }
    return 0;
}

static int qhmath_pool_run(struct qhmath_job *job) {
    for (int part = 1; part < WORKERS; ++part) {
        qhmath_workers[part - 1]->job = job;
        qurt_sem_up(&qhmath_workers[part - 1]->start);
    }
    job->status[0] = qhmath_run_part(job, 0);
    for (int part = 1; part < WORKERS; ++part)
        qurt_sem_down(&qhmath_workers[part - 1]->done);
    for (int part = 0; part < WORKERS; ++part)
        if (job->status[part]) return -1;
    return 0;
}

static int run_tile_fused(struct timing *timing) {
    memset(fused_amax, 0, sizeof(fused_amax));
    const uint64_t wall_start = HAP_perf_get_qtimer_count();
    uint64_t projection_ticks = 0, ffn_ticks = 0;
    uint64_t part_start = HAP_perf_get_qtimer_count();
    pack_activation();
    projection_ticks += HAP_perf_get_qtimer_count() - part_start;

    for (int c = 0; c < WIDTH / TILE; ++c) {
        part_start = HAP_perf_get_qtimer_count();
        if (project_tile(GATE_OP, c, tile_sums64, tile_gate_sums, TILE) ||
            project_tile(UP_OP, c, tile_sums64, tile_up_sums, TILE))
            return -1;
        projection_ticks += HAP_perf_get_qtimer_count() - part_start;

        part_start = HAP_perf_get_qtimer_count();
        for (int t = 0; t < ROWS; ++t) {
            const size_t row_at = (size_t)t * WIDTH + c * TILE;
            int32_t *gate_row = tile_gate_sums + (size_t)t * TILE;
            int32_t *up_row = tile_up_sums + (size_t)t * TILE;
            if (decoder_scale_output_hvx(gate_row, gate_scale + c * TILE, activation_scale,
                                         TILE, tile_gate) ||
                decoder_scale_output_hvx(up_row, up_scale + c * TILE, activation_scale,
                                         TILE, tile_up))
                return -1;
            for (int i = 0; i < TILE; ++i)
                fused_z[row_at + i] = tile_gate[i] /
                    (1.0f + expf(-tile_gate[i])) * tile_up[i];
            if (accumulate_amax(fused_z + row_at, fused_amax + t)) return -1;
        }
        ffn_ticks += HAP_perf_get_qtimer_count() - part_start;
    }

    part_start = HAP_perf_get_qtimer_count();
    for (int t = 0; t < ROWS; ++t) {
        decoder_quantize_values_exact_hvx(
            fused_z + (size_t)t * WIDTH, fused_amax[t], WIDTH,
            fused_aq + (size_t)t * WIDTH, fused_scale + t);
    }
    ffn_ticks += HAP_perf_get_qtimer_count() - part_start;
    timing->wall = HAP_perf_get_qtimer_count() - wall_start;
    timing->projection = projection_ticks;
    timing->ffn = ffn_ticks;
    return 0;
}

static int run_tile_fused_qhmath(struct timing *timing) {
    memset(qhmath_amax, 0, sizeof(qhmath_amax));
    const uint64_t wall_start = HAP_perf_get_qtimer_count();
    uint64_t projection_ticks = 0, ffn_ticks = 0;
    uint64_t part_start = HAP_perf_get_qtimer_count();
    pack_activation();
    projection_ticks += HAP_perf_get_qtimer_count() - part_start;

    for (int c = 0; c < WIDTH / TILE; ++c) {
        part_start = HAP_perf_get_qtimer_count();
        if (project_tile(GATE_OP, c, tile_sums64, tile_gate_sums, TILE) ||
            project_tile(UP_OP, c, tile_sums64, tile_up_sums, TILE))
            return -1;
        projection_ticks += HAP_perf_get_qtimer_count() - part_start;

        part_start = HAP_perf_get_qtimer_count();
        for (int t = 0; t < ROWS; ++t) {
            const size_t tile_at = (size_t)t * TILE;
            if (decoder_scale_output_hvx(tile_gate_sums + tile_at, gate_scale + c * TILE,
                                         activation_scale, TILE, worker_gate + tile_at) ||
                decoder_scale_output_hvx(tile_up_sums + tile_at, up_scale + c * TILE,
                                         activation_scale, TILE, worker_up + tile_at))
                return -1;
        }
        struct qhmath_job job = {.output_tile = c, .status = {0}};
        if (qhmath_pool_run(&job)) return -1;
        ffn_ticks += HAP_perf_get_qtimer_count() - part_start;
    }

    part_start = HAP_perf_get_qtimer_count();
    for (int t = 0; t < ROWS; ++t) {
        if (qhmath_amax[t] == UINT32_MAX) return -1;
        decoder_quantize_values_exact_hvx(
            qhmath_z + (size_t)t * WIDTH, qhmath_amax[t], WIDTH,
            qhmath_aq + (size_t)t * WIDTH, qhmath_scale + t);
    }
    ffn_ticks += HAP_perf_get_qtimer_count() - part_start;
    timing->wall = HAP_perf_get_qtimer_count() - wall_start;
    timing->projection = projection_ticks;
    timing->ffn = ffn_ticks;
    return 0;
}

static int check_reference_dots(void) {
    static const int rows[] = {0, 31, 63};
    static const int cols[] = {0, 31, 32, 2017, WIDTH - 1};
    int checked = 0;
    for (int op = 0; op < OPS; ++op) {
        const int64_t *sums = op == GATE_OP ? gate_sums : up_sums;
        for (size_t ri = 0; ri < sizeof(rows) / sizeof(rows[0]); ++ri)
            for (size_t ci = 0; ci < sizeof(cols) / sizeof(cols[0]); ++ci) {
                const int t = rows[ri], n = cols[ci];
                int64_t reference = 0;
                for (int k = 0; k < K; ++k)
                    reference += (int32_t)projections[op].weights[(size_t)n * K + k] *
                        activation[(size_t)t * K + k];
                if (sums[(size_t)t * WIDTH + n] != reference) return -1;
                ++checked;
            }
    }
    printf("DOT_CHECK samples=%d exact=1\n", checked);
    return 0;
}

static int compare_arms(void) {
    uint64_t output_mismatches = 0, aq_mismatches = 0;
    int amax_mismatches = 0, scale_mismatches = 0, nonfinite = 0;
    double error2 = 0.0, reference2 = 0.0;
    float max_abs = 0.0f;
    const size_t elements = (size_t)ROWS * WIDTH;
    for (size_t i = 0; i < elements; ++i) {
        if (!isfinite(staged_z[i]) || !isfinite(fused_z[i])) {
            ++nonfinite;
            continue;
        }
        const float error = fabsf(staged_z[i] - fused_z[i]);
        if (!isfinite(error)) {
            ++nonfinite;
            continue;
        }
        if (error > max_abs) max_abs = error;
        error2 += (double)error * error;
        reference2 += (double)staged_z[i] * staged_z[i];
        output_mismatches += memcmp(staged_z + i, fused_z + i, sizeof(float)) != 0;
        aq_mismatches += staged_aq[i] != fused_aq[i];
    }
    for (int t = 0; t < ROWS; ++t) {
        amax_mismatches += staged_amax[t] != fused_amax[t];
        scale_mismatches += memcmp(staged_scale + t, fused_scale + t, sizeof(float)) != 0;
    }
    if (!isfinite(error2) || !isfinite(reference2) || reference2 == 0.0) return -1;
    const double relative = sqrt(error2 / reference2);
    printf("COMPARE output_bitwise_mismatches=%llu a16_mismatches=%llu "
           "amax_mismatches=%d scale_mismatches=%d nonfinite=%d relative_l2=%.9g max_abs=%.9g\n",
           (unsigned long long)output_mismatches, (unsigned long long)aq_mismatches,
           amax_mismatches, scale_mismatches, nonfinite, relative, max_abs);
    return nonfinite || output_mismatches || aq_mismatches || amax_mismatches ||
        scale_mismatches || relative > 1e-7 || max_abs > 1e-6f ? -1 : 0;
}

static int compare_qhmath_arm(void) {
    uint64_t output_mismatches = 0, aq_mismatches = 0;
    int amax_mismatches = 0, scale_mismatches = 0, nonfinite = 0;
    double error2 = 0.0, reference2 = 0.0;
    float max_abs = 0.0f;
    const size_t elements = (size_t)ROWS * WIDTH;
    for (size_t i = 0; i < elements; ++i) {
        if (!isfinite(staged_z[i]) || !isfinite(qhmath_z[i])) {
            ++nonfinite;
            continue;
        }
        const float delta = qhmath_z[i] - staged_z[i];
        const float error = fabsf(delta);
        if (!isfinite(error)) {
            ++nonfinite;
            continue;
        }
        if (error > max_abs) max_abs = error;
        error2 += (double)delta * delta;
        reference2 += (double)staged_z[i] * staged_z[i];
        output_mismatches += memcmp(staged_z + i, qhmath_z + i, sizeof(float)) != 0;
        aq_mismatches += staged_aq[i] != qhmath_aq[i];
    }
    for (int t = 0; t < ROWS; ++t) {
        amax_mismatches += staged_amax[t] != qhmath_amax[t];
        scale_mismatches += memcmp(staged_scale + t, qhmath_scale + t, sizeof(float)) != 0;
    }
    if (!isfinite(error2) || !isfinite(reference2) || reference2 == 0.0) return -1;
    const double relative = sqrt(error2 / reference2);
    printf("QHMATH_COMPARE output_mismatches=%llu a16_mismatches=%llu "
           "amax_mismatches=%d scale_mismatches=%d nonfinite=%d relative_l2=%.9g max_abs=%.9g "
           "gate=2e-6/2e-5\n",
           (unsigned long long)output_mismatches, (unsigned long long)aq_mismatches,
           amax_mismatches, scale_mismatches, nonfinite, relative, max_abs);
    return nonfinite || !isfinite(relative) || relative > 2e-6 || max_abs > 2e-5f ? -1 : 0;
}

static int verify_zero_activation(void) {
    memset(activation, 0, (size_t)ROWS * K * sizeof(*activation));
    struct timing ignored;
    if (run_staged(&ignored) || run_tile_fused(&ignored) ||
        run_tile_fused_qhmath(&ignored))
        return -1;
    for (int row = 0; row < ROWS; ++row) {
        if (staged_amax[row] || fused_amax[row] || qhmath_amax[row] ||
            staged_scale[row] != 0.0f || fused_scale[row] != 0.0f ||
            qhmath_scale[row] != 0.0f)
            return -1;
    }
    for (size_t i = 0; i < (size_t)ROWS * WIDTH; ++i)
        if (staged_z[i] || fused_z[i] || qhmath_z[i] ||
            staged_aq[i] || fused_aq[i] || qhmath_aq[i])
            return -1;
    puts("BOUNDARY zero_activation=PASS zero_amax=0 zero_scale=0");
    return 0;
}

static int run_arm(int arm, struct timing *timing) {
    if (arm == STAGED) return run_staged(timing);
    if (arm == TILE_FUSED) return run_tile_fused(timing);
    return run_tile_fused_qhmath(timing);
}

static uint64_t median3(uint64_t values[REPS]) {
    for (int i = 1; i < REPS; ++i)
        for (int j = i; j > 0 && values[j] < values[j - 1]; --j) {
            const uint64_t value = values[j];
            values[j] = values[j - 1];
            values[j - 1] = value;
        }
    return values[REPS / 2];
}

static int verify_timings(void) {
    struct timing samples[ARMS][REPS];
    struct timing warmup;
    for (int arm = 0; arm < ARMS; ++arm)
        if (run_arm(arm, &warmup)) return -1;

    for (int rep = 0; rep < REPS; ++rep) {
        for (int offset = 0; offset < ARMS; ++offset) {
            const int arm = (rep + offset) % ARMS;
            if (run_arm(arm, &samples[arm][rep])) return -1;
        }
    }

    for (int arm = 0; arm < ARMS; ++arm) {
        uint64_t wall[REPS], projection[REPS], ffn[REPS];
        for (int rep = 0; rep < REPS; ++rep) {
            wall[rep] = samples[arm][rep].wall;
            projection[rep] = samples[arm][rep].projection;
            ffn[rep] = samples[arm][rep].ffn;
            const char *name = arm == STAGED ? "staged_full_projection" :
                arm == TILE_FUSED ? "alternating_tile_exact" : "alternating_tile_qhmath_4worker";
            printf("SAMPLE arm=%s rep=%d wall_ms=%.3f projection_ms=%.3f ffn_ms=%.3f\n",
                   name,
                   rep + 1, wall[rep] / 19200.0,
                   projection[rep] / 19200.0, ffn[rep] / 19200.0);
        }
        const char *name = arm == STAGED ? "staged_full_projection" :
            arm == TILE_FUSED ? "alternating_tile_exact" : "alternating_tile_qhmath_4worker";
        printf("TIME arm=%s rows=%d outputs=%d K=%d warmup=1 reps=%d wall_p50_ms=%.3f "
               "projection_p50_ms=%.3f ffn_p50_ms=%.3f\n",
               name,
               ROWS, WIDTH, K, REPS, median3(wall) / 19200.0,
               median3(projection) / 19200.0, median3(ffn) / 19200.0);
    }
    puts("TIMING_SCOPE hmx_projection_thread=1 swiglu_workers=4 swiglu=qhmath_hvx_exp_af "
         "quantize=exact_hvx production_dispatch=0 complete_decoder_block=0");
    return 0;
}

static void cleanup(void) {
    for (int op = 0; op < OPS; ++op) {
        free(projections[op].packed);
        free(projections[op].weight_sum);
        free(projections[op].weights);
    }
    free(qhmath_aq);
    free(qhmath_z);
    free(fused_aq);
    free(staged_aq);
    free(fused_z);
    free(staged_z);
    free(staged_up);
    free(staged_gate);
    free(up_scale);
    free(gate_scale);
    free(up_sums);
    free(gate_sums);
    free(activation);
}

int main(int argc, char **argv) {
    if (argc > 1 && !freopen(argv[1], "w", stdout)) {
        fail("report open");
        return 2;
    }
    if (allocate_data()) {
        fail("allocation");
        cleanup();
        return 2;
    }
    init_activation();
    for (int op = 0; op < OPS; ++op)
        if (prepare_weights(op)) {
            fail("weight packing");
            cleanup();
            return 2;
        }
    if (qhmath_pool_start()) {
        fail("qhmath worker creation");
        cleanup();
        return 2;
    }

    uint32_t vtcm_size = 0, fp16_rate = 0;
    if (hexkl_micro_hw_init(&vtcm, &vtcm_size, &fp16_rate) || !vtcm) {
        fail("HMX init");
        qhmath_pool_stop();
        cleanup();
        return 2;
    }
    const uint32_t need = CONFIG_AT + hexkl_micro_hmx_config_size();
    printf("HMX_SETUP rows=%d gate_up_outputs=%d input_width=%d tile=%d "
           "vtcm=%u need=%u fp16_rate=%u\n",
           ROWS, WIDTH, K, TILE, (unsigned)vtcm_size, (unsigned)need, (unsigned)fp16_rate);
    if (need > vtcm_size) {
        fail("insufficient VTCM");
        qhmath_pool_stop();
        cleanup();
        return 2;
    }
    if (hexkl_micro_hmx_lock()) {
        fail("HMX lock");
        qhmath_pool_stop();
        cleanup();
        return 2;
    }
    if (hexkl_micro_hmx_setup_acc_read_int32(vtcm, CONFIG_AT)) {
        fail("HMX lock/setup");
        const int unlock_rc = hexkl_micro_hmx_unlock();
        qhmath_pool_stop();
        cleanup();
        return unlock_rc ? 3 : 2;
    }

    struct timing ignored;
    int rc = run_staged(&ignored);
    if (!rc) rc = run_tile_fused(&ignored);
    if (!rc) rc = run_tile_fused_qhmath(&ignored);
    if (!rc) rc = check_reference_dots();
    if (!rc) rc = compare_arms();
    if (!rc) rc = compare_qhmath_arm();
    if (!rc) rc = verify_zero_activation();
    if (!rc) {
        init_activation();
        rc = run_staged(&ignored) || run_tile_fused(&ignored) ||
            run_tile_fused_qhmath(&ignored) || check_reference_dots() || compare_arms() ||
            compare_qhmath_arm();
    }
    if (!rc) rc = verify_timings();
    const int unlock_rc = hexkl_micro_hmx_unlock();
    qhmath_pool_stop();
    cleanup();
    printf("HMX_FFN_PROBE status=%s setup=%d unlock=%d real_hmx=1 "
           "production_shape=64x4864x896 generated_amax=1\n",
           rc || unlock_rc ? "FAIL" : "PASS", rc, unlock_rc);
    fflush(stdout);
    return rc || unlock_rc ? 1 : 0;
}
