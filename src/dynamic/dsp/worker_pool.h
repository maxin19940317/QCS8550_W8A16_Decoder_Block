// Persistent QuRT workers that split one linear projection by output rows. The calling thread takes
// part 0. Each part computes its own exact sums and applies the same scalar tail, so the result does
// not depend on the worker count.
#ifndef QCS_DECODER_BLOCK_MT_POOL_H
#define QCS_DECODER_BLOCK_MT_POOL_H
#include "linear_hvx.h"
#include "kernels.h"
#include <qurt.h>
#include <stdlib.h>
#ifdef DECODER_BLOCK_T512_PROFILE_AB
#include <HAP_perf.h>
#endif
#ifdef DECODER_BLOCK_HMX
#include <math.h>
#endif
#ifdef DECODER_BLOCK_FF
#include "ffn_parallel.h"
#endif
#ifdef DECODER_BLOCK_T512_PREP_WORKERS
#include "prefill_prepare.h"
#endif
#if DECODER_BLOCK_ATTN_WORKERS > 1
#include "attention_split.h"
#endif

enum { DECODER_BLOCK_MT_MAX = 4, DECODER_BLOCK_MT_STACK = 8192 };

#ifdef DECODER_BLOCK_HMX
// Scaling and the finiteness check of HMX sums, split by output columns.
struct decoder_block_tail {
    const int64_t *sum;             // [tokens][count]
    const int32_t *sum32;           // the same sums as INT32, or NULL when one does not fit
    const float *scale, *a_scales;  // per output, per token
    float *y;
    int tokens, count, stride;
    int *nonfinite;                 // one flag per part
};

static void decoder_block_tail_part(const struct decoder_block_tail *tail, int part, int parts) {
    const int n = tail->count / parts, begin = part * n;
    int bad = 0;
    for (int t = 0; t < tail->tokens; ++t) {
        float *y = tail->y + (size_t)t * tail->stride + begin;
        const float *d = tail->scale + begin;
#ifdef DECODER_BLOCK_TAIL_EXACT
        const int32_t *s32 = tail->sum32 ? tail->sum32 + (size_t)t * tail->count + begin : NULL;
        if (s32 && !(((uintptr_t)s32 | (uintptr_t)d | (uintptr_t)y) & 127)) {
            bad |= decoder_scale_output_hvx(s32, d, tail->a_scales[t], n, y);
            continue;
        }
#ifdef DECODER_BLOCK_T512_PROJECTION
        if (!tail->sum) {
            bad = 1;
            break;
        }
#endif
#endif
        decoder_scale_output(tail->sum + (size_t)t * tail->count + begin, d, tail->a_scales[t], n, y);
        for (int i = 0; i < n; ++i) bad |= !isfinite(y[i]);
    }
    tail->nonfinite[part] = bad;
}
#endif

struct decoder_block_job {
    const int8_t *w;
    const int16_t *aq;
    const float *scale;
    float a_scale;
    int width, count, parts;
    int64_t *sum;
    float *y;
#ifdef DECODER_BLOCK_PFB
    int tokens;             // 0 selects the single-row form above
    const float *a_scales;  // one per token; `aq` holds tokens * width values
    int y_stride;           // floats between the outputs of consecutive tokens
#endif
#ifdef DECODER_BLOCK_FF
    const struct decoder_block_ff *ff;  // non-NULL selects the FFN split instead of a projection
#endif
#ifdef DECODER_BLOCK_T512_PREP_WORKERS
    const struct decoder_block_prep *prep;
#ifdef DECODER_BLOCK_T512_ROPE_PAR
    const struct decoder_block_rope_job *rope;
#endif
#endif
#if DECODER_BLOCK_ATTN_WORKERS > 1
    const struct decoder_block_attn *attn;  // non-NULL selects the attention split instead of a projection
#endif
#ifdef DECODER_BLOCK_T512_PROFILE_AB
    uint64_t *attn_wait_ticks;
#endif
#ifdef DECODER_BLOCK_HMX
    const struct decoder_block_tail *tail;  // non-NULL selects the HMX output tail
#endif
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
    const struct decoder_block_ffn_tile *ffn_tile;
#endif
};

struct decoder_block_worker {
    uint8_t low[DECODER_BLOCK_FFN] __attribute__((aligned(128)));
    int8_t high[DECODER_BLOCK_FFN] __attribute__((aligned(128)));
    qurt_sem_t start, done;
    qurt_thread_t id;
    void *stack;
    const struct decoder_block_job *job;  // NULL asks the worker to exit
    int part;
};

struct decoder_block_pool {
    struct decoder_block_worker *worker[DECODER_BLOCK_MT_MAX - 1];
    int helpers;
};

static void decoder_block_part_run(const struct decoder_block_job *j, int part, uint8_t *low, int8_t *high) {
#ifdef DECODER_BLOCK_T512_PREP_WORKERS
    if (j->prep) {
        decoder_block_prepare_part(j->prep, part, j->parts);
        return;
    }
#ifdef DECODER_BLOCK_T512_ROPE_PAR
    if (j->rope) {
        decoder_block_rope_part(j->rope, part, j->parts);
        return;
    }
#endif
#endif
#ifdef DECODER_BLOCK_HMX
    if (j->tail) {
        decoder_block_tail_part(j->tail, part, j->parts);
        return;
    }
#endif
#ifdef DECODER_BLOCK_FF
    if (j->ff) {
        decoder_block_ff_part(j->ff, part, j->parts);
        return;
    }
#endif
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
    if (j->ffn_tile) {
        decoder_block_ffn_tile_part(j->ffn_tile, part, j->parts);
        return;
    }
#endif
#if DECODER_BLOCK_ATTN_WORKERS > 1
    if (j->attn) {
        decoder_block_attn_part(j->attn, part, j->parts);
        return;
    }
#endif
    const int n = j->count / j->parts, begin = part * n;
#ifdef DECODER_BLOCK_PFB
    if (j->tokens) {
        // One tile of weight rows serves every token before the next tile is touched.
        for (int o = begin; o < begin + n; o += DECODER_BLOCK_PF_TILE) {
            const int m = begin + n - o < DECODER_BLOCK_PF_TILE ? begin + n - o : DECODER_BLOCK_PF_TILE;
            for (int t = 0; t < j->tokens; ++t) {
                decoder_linear_dot(j->w + (size_t)o * j->width, j->aq + (size_t)t * j->width, j->width, m, low, high,
                       j->sum + begin, 0, 0, j->w + (size_t)j->width * j->count);
                decoder_scale_output(j->sum + begin, j->scale + o, j->a_scales[t], m, j->y + (size_t)t * j->y_stride + o);
            }
        }
        return;
    }
#endif
    decoder_linear_dot(j->w + (size_t)begin * j->width, j->aq, j->width, n, low, high, j->sum + begin, 0, 0,
           j->w + (size_t)j->width * j->count);
    decoder_scale_output(j->sum + begin, j->scale + begin, j->a_scale, n, j->y + begin);
}

// Single-worker builds use only decoder_block_part_run.
#ifdef DECODER_BLOCK_MT
static void decoder_block_worker_main(void *arg) {
    struct decoder_block_worker *w = arg;
    for (;;) {
        qurt_sem_down(&w->start);
        if (!w->job) break;
        decoder_block_part_run(w->job, w->part, w->low, w->high);
        qurt_sem_up(&w->done);
    }
    qurt_thread_exit(0);
}

// Joins and frees the workers in reverse creation order.
static void decoder_block_pool_stop(struct decoder_block_pool *pool) {
    while (pool->helpers) {
        struct decoder_block_worker *w = pool->worker[--pool->helpers];
        int status;
        w->job = NULL;
        qurt_sem_up(&w->start);
        qurt_thread_join(w->id, &status);
        qurt_sem_destroy(&w->done);
        qurt_sem_destroy(&w->start);
        free(w->stack);
        free(w);
    }
}

static int decoder_block_pool_start(struct decoder_block_pool *pool, int threads) {
    const int priority = qurt_thread_get_priority(qurt_thread_get_id());
    pool->helpers = 0;
    for (int i = 0; i + 1 < threads; ++i) {
        struct decoder_block_worker *w = memalign(128, sizeof(*w));
        void *stack = memalign(128, DECODER_BLOCK_MT_STACK);
        if (!w || !stack) {
            free(stack);
            free(w);
            decoder_block_pool_stop(pool);
            return -1;
        }
        w->stack = stack;
        w->part = i + 1;
        qurt_sem_init_val(&w->start, 0);
        qurt_sem_init_val(&w->done, 0);
        qurt_thread_attr_t attr;
        char name[] = "dbw0";
        name[3] = (char)('1' + i);
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, name);
        qurt_thread_attr_set_detachstate(&attr, QURT_THREAD_ATTR_CREATE_JOINABLE);
        qurt_thread_attr_set_stack_size(&attr, DECODER_BLOCK_MT_STACK);
        qurt_thread_attr_set_stack_addr(&attr, stack);
        qurt_thread_attr_set_priority(&attr, priority);
        if (qurt_thread_create(&w->id, &attr, decoder_block_worker_main, w)) {
            qurt_sem_destroy(&w->done);
            qurt_sem_destroy(&w->start);
            free(stack);
            free(w);
            decoder_block_pool_stop(pool);
            return -1;
        }
        pool->worker[pool->helpers++] = w;
    }
    return 0;
}

// job->parts must not exceed the thread count given to decoder_block_pool_start and must divide job->count.
static void decoder_block_pool_run(struct decoder_block_pool *pool, const struct decoder_block_job *job, uint8_t *low, int8_t *high) {
    for (int i = 0; i + 1 < job->parts; ++i) {
        pool->worker[i]->job = job;
        qurt_sem_up(&pool->worker[i]->start);
    }
    decoder_block_part_run(job, 0, low, high);
#ifdef DECODER_BLOCK_T512_PROFILE_AB
    const uint64_t wait_start = job->attn_wait_ticks ? HAP_perf_get_qtimer_count() : 0;
#endif
    for (int i = 0; i + 1 < job->parts; ++i) qurt_sem_down(&pool->worker[i]->done);
#ifdef DECODER_BLOCK_T512_PROFILE_AB
    if (job->attn_wait_ticks) *job->attn_wait_ticks += HAP_perf_get_qtimer_count() - wait_start;
#endif
}
#endif
#endif
