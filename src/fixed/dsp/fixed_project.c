#include "fixed_project.h"
#include "decoder_block.h"
#ifndef __hexagon__
#include <malloc.h>  // memalign; the Hexagon library declares it in stdlib.h.
#endif
#include <stdlib.h>
#include <math.h>
#include <string.h>
#ifdef __HVX__
#include "linear_hvx.h"
#endif
#ifdef FIXED_THREADS
#include <qurt.h>
#endif
#ifdef FIXED_PREFILL_SOFTMAX
#include "fixed_prefill_softmax.h"
#endif

enum { PARTS = DECODER_BLOCK_FIXED_WORKERS, STACK = 8192 };

#ifdef FIXED_PREFILL_SOFTMAX
struct prefill_softmax_job {
    const uint16_t *scores, *table;
    uint16_t *probability;
    size_t entries;
    size_t rows, first;
    int allow_hvx;
    int *status;
};
#endif

#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
struct prefill_encode_job {
    const float *input;
    uint16_t *codes;
    size_t rows, width;
    struct fixed_encoding out;
    struct fixed_input_range range;
};
#endif

struct job {
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
    const struct prefill_encode_job *encode;
#endif
    const struct fixed_projection *w;
    const uint16_t *x;
    const int16_t *centered;  // x - 32768, read by the HVX dot.
    struct fixed_encoding in, out;
    uint16_t *y;
    int64_t *sum;
    const struct fixed_attention *attention;  // non-NULL selects the heads instead of a projection
    const struct fixed_ffn *ffn;              // non-NULL selects SwiGLU instead of a projection
#ifdef FIXED_PREFILL_SOFTMAX
    const struct prefill_softmax_job *prefill_softmax;
#endif
};

// Scratch of one part.
struct part {
    uint8_t low[DECODER_BLOCK_FFN] __attribute__((aligned(128)));
    int8_t high[DECODER_BLOCK_FFN] __attribute__((aligned(128)));
    struct fixed_attention_scratch attention;
#ifdef FIXED_THREADS
    qurt_sem_t start, done;
    qurt_thread_t id;
    void *stack;
    const struct job *job;  // NULL asks the worker to exit.
    int index;
#endif
};

struct fixed_projector {
    int16_t centered[DECODER_BLOCK_FFN] __attribute__((aligned(128)));
    int64_t sum[DECODER_BLOCK_FFN];
    struct part *part[PARTS];
    int helpers;
};

static void run_part(const struct job *j, int index, struct part *scratch) {
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
    if (j->encode) {
        const struct prefill_encode_job *work = j->encode;
        const size_t part = (size_t)index;
        const size_t count = work->rows / PARTS, extra = work->rows % PARTS;
        const size_t first = part * count + (part < extra ? part : extra);
        const size_t length = count + (part < extra);
        const size_t at = first * work->width;
        fixed_input_encode_finite(work->input + at, length * work->width,
                                  work->range, work->out, work->codes + at);
        return;
    }
#endif

#ifdef FIXED_PREFILL_SOFTMAX
    if (j->prefill_softmax) {
        const struct prefill_softmax_job *a = j->prefill_softmax;
        const size_t rows = a->rows;
        const size_t jobs = DECODER_BLOCK_HIDDEN / DECODER_BLOCK_HEAD * rows;
        a->status[index] = 0;
        for (size_t i = index; i < jobs; i += PARTS) {
            const size_t row = i % rows, at = i * DECODER_BLOCK_BATCH;
            const size_t visible = a->first + row + 1;
            if (fixed_prefill_softmax(a->scores + at, visible, a->table, a->entries,
                                      a->allow_hvx, a->probability + at)) {
                a->status[index] = -1;
                break;
            }
            memset(a->probability + at + visible, 0,
                   (DECODER_BLOCK_BATCH - visible) * sizeof(*a->probability));
        }
        return;
    }
#endif
    if (j->attention) {
#ifdef DECODER_BLOCK_PROFILE
        for (int i = 0; i < FIXED_ATTENTION_TICKS; ++i) scratch->attention.ticks[i] = 0;
#endif
        for (size_t head = (size_t)index; head < DECODER_BLOCK_HIDDEN / DECODER_BLOCK_HEAD; head += PARTS)
            fixed_attend(j->attention, head, &scratch->attention);
        return;
    }
    if (j->ffn) {
        const struct fixed_ffn *f = j->ffn;
        const size_t count = DECODER_BLOCK_FFN / PARTS, first = (size_t)index * count;
        fixed_swiglu(f->gate + first, f->up + first, f->table, f->silu, f->up_in, f->out, count, f->y + first);
        return;
    }
    const struct fixed_projection *w = j->w;
    const size_t count = w->rows / PARTS, first = (size_t)index * count;
#ifdef __HVX__
    decoder_linear_dot(w->codes + first * w->width, j->centered, (int)w->width, (int)count, scratch->low, scratch->high,
                       j->sum + first, 0, 0, w->codes + w->rows * w->width);
    for (size_t n = first; n < first + count; ++n) {
        // sum(w * u) = sum(w * (u - 32768)) + 32768 * sum(w), exactly.
        const int64_t product = j->sum[n] + (int64_t)32768 * w->row_sums[n];
        j->y[n] = fixed_product_code(product, w->row_sums[n], j->in.offset,
                                     (double)w->scales[n] * j->in.scale / j->out.scale, j->out);
    }
#else
    fixed_matmul(w->codes + first * w->width, w->scales + first, count, w->width, j->x, j->in, j->out, j->y + first);
#endif
}

#ifdef FIXED_THREADS
static void fixed_worker_main(void *arg) {
    struct part *p = arg;
    for (;;) {
        qurt_sem_down(&p->start);
        if (!p->job) break;
        run_part(p->job, p->index, p);
        qurt_sem_up(&p->done);
    }
    qurt_thread_exit(0);
}

static int start_worker(struct part *p, int index) {
    p->stack = memalign(128, STACK);
    if (!p->stack) return -1;
    p->index = index;
    qurt_sem_init_val(&p->start, 0);
    qurt_sem_init_val(&p->done, 0);
    qurt_thread_attr_t attr;
    char name[] = "fxw0";
    name[3] = (char)('0' + index);
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_name(&attr, name);
    qurt_thread_attr_set_detachstate(&attr, QURT_THREAD_ATTR_CREATE_JOINABLE);
    qurt_thread_attr_set_stack_size(&attr, STACK);
    qurt_thread_attr_set_stack_addr(&attr, p->stack);
    qurt_thread_attr_set_priority(&attr, qurt_thread_get_priority(qurt_thread_get_id()));
    if (qurt_thread_create(&p->id, &attr, fixed_worker_main, p)) {
        qurt_sem_destroy(&p->done);
        qurt_sem_destroy(&p->start);
        free(p->stack);
        return -1;
    }
    return 0;
}
#endif

void fixed_projector_destroy(struct fixed_projector *p) {
    if (!p) return;
#ifdef FIXED_THREADS
    while (p->helpers) {  // Reverse creation order.
        struct part *w = p->part[p->helpers--];
        int status;
        w->job = NULL;
        qurt_sem_up(&w->start);
        qurt_thread_join(w->id, &status);
        qurt_sem_destroy(&w->done);
        qurt_sem_destroy(&w->start);
        free(w->stack);
    }
#endif
    for (int i = PARTS - 1; i >= 0; --i) free(p->part[i]);
    free(p);
}

int fixed_projector_create(struct fixed_projector **out) {
    *out = NULL;
    struct fixed_projector *p = memalign(128, sizeof(*p));
    if (!p) return DECODER_BLOCK_RESOURCE;
    p->helpers = 0;
    int ok = 1;
    for (int i = 0; i < PARTS; ++i) {
        p->part[i] = memalign(128, sizeof(struct part));
        ok &= p->part[i] != NULL;
    }
#ifdef FIXED_THREADS
    // The calling thread takes part 0.
    for (int i = 1; ok && i < PARTS; ++i) {
        ok = !start_worker(p->part[i], i);
        p->helpers += ok;
    }
#endif
    if (!ok) {
        fixed_projector_destroy(p);
        return DECODER_BLOCK_RESOURCE;
    }
    *out = p;
    return DECODER_BLOCK_OK;
}

static void dispatch(struct fixed_projector *p, const struct job *job) {
#ifdef FIXED_THREADS
    for (int i = 1; i < PARTS; ++i) {
        p->part[i]->job = job;
        qurt_sem_up(&p->part[i]->start);
    }
    run_part(job, 0, p->part[0]);
    for (int i = 1; i < PARTS; ++i) qurt_sem_down(&p->part[i]->done);
#else
    for (int i = 0; i < PARTS; ++i) run_part(job, i, p->part[i]);
#endif
}

#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
int fixed_prefill_encode_parallel(struct fixed_projector *pool, const float *input, size_t rows,
                                  size_t width, struct fixed_encoding out, uint16_t *codes) {
    struct prefill_encode_job work = {.input = input, .codes = codes, .rows = rows, .width = width, .out = out};
    if (!pool || !input || !codes || !rows || !width || rows > SIZE_MAX / width ||
        fixed_input_range_prepare(out, &work.range)) return -1;
    const size_t count = rows * width;
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_HVX
    if (!fixed_input_finite_hvx(input, count)) return -1;
#else
    for (size_t i = 0; i < count; ++i)
        if (!isfinite(input[i])) return -1;
#endif
    const struct job job = {.encode = &work};
    dispatch(pool, &job);
    return 0;
}
#endif

void fixed_project(struct fixed_projector *p, const struct fixed_projection *w, const uint16_t *x,
                   struct fixed_encoding in, struct fixed_encoding out, uint16_t *y) {
    for (size_t k = 0; k < w->width; ++k) p->centered[k] = (int16_t)((int32_t)x[k] - 32768);
    const struct job job = {.w = w, .x = x, .centered = p->centered, .in = in, .out = out, .y = y, .sum = p->sum};
    dispatch(p, &job);
}

void fixed_pool_attend(struct fixed_projector *p, const struct fixed_attention *a) {
    const struct job job = {.attention = a};
    dispatch(p, &job);
#ifdef DECODER_BLOCK_PROFILE
    // Workers only write their own scratch. Initializing the totals is part of FIXED_START.
    for (int part = 0; part < PARTS; ++part)
        for (int i = 0; i < FIXED_ATTENTION_TICKS; ++i)
            fixed_ticks[FIXED_SEG_QK_WORK + i] += p->part[part]->attention.ticks[i];
#endif
}

void fixed_pool_swiglu(struct fixed_projector *p, const struct fixed_ffn *f) {
    const struct job job = {.ffn = f};
    dispatch(p, &job);
}

#ifdef FIXED_PREFILL_SOFTMAX
int fixed_pool_prefill_softmax(struct fixed_projector *p, const uint16_t *scores, const uint16_t *table,
                               size_t entries, int allow_hvx, uint16_t *probability) {
    return fixed_pool_prefill_softmax_tile(p, scores, DECODER_BLOCK_BATCH, 0, table,
                                           entries, allow_hvx, probability);
}

int fixed_pool_prefill_softmax_tile(struct fixed_projector *p, const uint16_t *scores,
                                    size_t rows, size_t first, const uint16_t *table,
                                    size_t entries, int allow_hvx, uint16_t *probability) {
    if (!p || !scores || !table || !probability || !rows || rows > DECODER_BLOCK_BATCH ||
        first > DECODER_BLOCK_BATCH - rows || !entries || entries > 65536 ||
        table[0] != 32768 || (entries <= 65535 && table[entries - 1])) return -1;
    int status[PARTS];
    const struct prefill_softmax_job softmax = {
        scores, table, probability, entries, rows, first, allow_hvx, status
    };
    const struct job j = {.prefill_softmax = &softmax};
    dispatch(p, &j);
    for (int part = 0; part < PARTS; ++part)
        if (status[part]) return status[part];
    return 0;
}
#endif
