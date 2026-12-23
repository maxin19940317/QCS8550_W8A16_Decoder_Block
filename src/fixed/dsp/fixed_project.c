#include "fixed_project.h"
#include "decoder_block.h"
#ifndef __hexagon__
#include <malloc.h>  // memalign; the Hexagon library declares it in stdlib.h.
#endif
#include <stdlib.h>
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
#ifdef DECODER_BLOCK_FIXED_HMX_PROJ
#define FIXED_PROJECTOR_HMX
#include "fixed_prefill_hmx.h"
#include <limits.h>
#endif

enum { PARTS = DECODER_BLOCK_FIXED_WORKERS, STACK = 8192 };
#if defined(DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE) || defined(DECODER_BLOCK_FIXED_T512_RMS_PROFILE)
#include "fixed_profile.h"
static qurt_thread_t diagnostic_threads[PARTS];
#endif
#ifdef DECODER_BLOCK_FIXED_T512_RMS_PROFILE
struct decoder_fixed_rms_sample fixed_rms_diagnostics[2][4];
static unsigned diagnostic_rms_stage;
void fixed_prefill_rms_diagnostic_stage(unsigned stage) { diagnostic_rms_stage = stage; }
struct decoder_fixed_rms_sample *fixed_prefill_rms_diagnostic_slot(void) {
    const qurt_thread_t id = qurt_thread_get_id();
    for (int i = 0; i < PARTS; ++i)
        if (diagnostic_threads[i] == id) return &fixed_rms_diagnostics[diagnostic_rms_stage][i];
    return NULL;
}
#endif
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE
struct decoder_fixed_swiglu_sample fixed_swiglu_diagnostics[4];
uint64_t fixed_prefill_swiglu_lut_now(void) { return fixed_ticks_now(); }
void fixed_prefill_swiglu_lut_record(uint64_t lookup, uint64_t math, uint64_t fallback,
                                    uint64_t samples, uint64_t rejected_blocks) {
    const qurt_thread_t id = qurt_thread_get_id();
    for (int i = 0; i < PARTS; ++i) if (diagnostic_threads[i] == id) {
        struct decoder_fixed_swiglu_sample *s = &fixed_swiglu_diagnostics[i];
        s->lookup_ticks += lookup; s->math_ticks += math; s->fallback_ticks += fallback;
        s->samples += samples; s->rejected_blocks += rejected_blocks;
        return;
    }
}
#endif
#ifdef FIXED_PROJECTOR_HMX
enum { HMX_MAX_WIDTH = 4864 };
#endif

#ifdef FIXED_PREFILL_SOFTMAX
struct prefill_softmax_job {
    const uint16_t *scores, *table;
    uint16_t *probability;
    size_t entries;
    size_t rows, first;
    int allow_hvx;
    int *status;
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
    const struct fixed_av_panel *av_panel;
#endif
};
#endif

#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
#include "fixed_prefill_kernels.h"
struct prefill_rows_job {
    enum fixed_prefill_row_op op;
    const void *context;
    size_t rows;
    int *status;
};
#endif

struct job {
    const struct fixed_projection *w;
    const uint16_t *x;
    const int16_t *centered;  // x - 32768, read by the HVX dot.
    struct fixed_encoding in, out;
    uint16_t *y;
    int64_t *sum;
    const struct fixed_attention *attention;  // non-NULL selects the heads instead of a projection
    const struct fixed_ffn *ffn;              // non-NULL selects SwiGLU instead of a projection
#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
    const struct prefill_rows_job *prefill_rows;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
    int bg_op;
    const void *bg_context;
    int *bg_status;
#endif
#endif
#ifdef FIXED_PREFILL_SOFTMAX
    const struct prefill_softmax_job *prefill_softmax;
#endif
};

// Scratch of one part.
struct part {
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_NATIVE_QF32
    uint16_t probability_row[4 * DECODER_BLOCK_BATCH] __attribute__((aligned(128)));
#else
    uint16_t probability_row[DECODER_BLOCK_BATCH] __attribute__((aligned(128)));
#endif
#endif
    uint8_t low[DECODER_BLOCK_FFN] __attribute__((aligned(128)));
    int8_t high[DECODER_BLOCK_FFN] __attribute__((aligned(128)));
    struct fixed_attention_scratch attention;
#ifdef FIXED_THREADS
    qurt_sem_t start, done;
    qurt_thread_t id;
    void *stack;
    const struct job *job;  // NULL asks the worker to exit.
    int index;
    int state;  // 0=STOPPED, 1=RUNNING, 2=EXIT_REQUESTED
#endif
};

struct fixed_projector {
    int16_t centered[DECODER_BLOCK_FFN] __attribute__((aligned(128)));
    int64_t sum[DECODER_BLOCK_FFN];
    struct part *part[PARTS];
    int helpers;
    int cleanup_pending;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
    struct job bg_job;
    int bg_status[PARTS];
    int bg_active;
#endif
#ifdef FIXED_PROJECTOR_HMX
    struct fixed_prefill_hmx *hmx;
    uint16_t *hmx_input;
    const struct fixed_projection *hmx_weights;
#endif
};

static void run_part(const struct job *j, int index, struct part *scratch) {
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
    if (j->bg_context) {
#ifdef DECODER_BLOCK_FIXED_T512_QK_PIPELINE
        if (j->bg_op == FIXED_BG_OP_QK_PIPE) {
            j->bg_status[index] = fixed_prefill_qk_pipeline_worker(j->bg_context, index - 1, PARTS - 1);
            return;
        }
#endif
        j->bg_status[index] = fixed_prefill_proj_pipeline_worker(j->bg_context, index - 1, PARTS - 1);
        return;
    }
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
    if (j->prefill_rows) {
        const struct prefill_rows_job *r = j->prefill_rows;
        const size_t count = r->rows / PARTS, extra = r->rows % PARTS;
        const size_t part = (size_t)index;
        const size_t first = part * count + (part < extra ? part : extra);
        const size_t length = count + (part < extra);
        int status = 0;
        if (length) {
            switch (r->op) {
            case FIXED_PREFILL_ROWS_REQUANT:
                status = fixed_prefill_requant_part(r->context, first, length);
                break;
            case FIXED_PREFILL_ROWS_RMS:
                status = fixed_prefill_rms_part(r->context, first, length);
                break;
            case FIXED_PREFILL_ROWS_ROPE:
                status = fixed_prefill_rope_part(r->context, first, length);
                break;
#ifdef DECODER_BLOCK_FIXED_T512_SWIGLU_PARALLEL
            case FIXED_PREFILL_ROWS_SWIGLU:
                status = fixed_prefill_swiglu_part(r->context, first, length, part);
                break;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_INPUT_PARALLEL
            case FIXED_PREFILL_ROWS_ENCODE:
                fixed_prefill_encode_part(r->context, first, length);
                break;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL
            case FIXED_PREFILL_ROWS_ACT_PACK:
                status = fixed_prefill_hmx_act_pack_part(r->context, first, length);
                break;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_COMMIT_OPT
            case FIXED_PREFILL_ROWS_COMMIT:
                status = fixed_prefill_commit_part(r->context, first, length);
                break;
#endif
#ifdef DECODER_BLOCK_FIXED_T512_ADD_PARALLEL
            case FIXED_PREFILL_ROWS_ADD:
                status = fixed_prefill_add_part(r->context, first, length);
                break;
#endif
            case FIXED_PREFILL_ROWS_COUNT:
                status = -1;
                break;
            }
        }
        r->status[index] = status;
        return;
    }
#endif
#ifdef FIXED_PREFILL_SOFTMAX
    if (j->prefill_softmax) {
        const struct prefill_softmax_job *a = j->prefill_softmax;
        const size_t rows = a->rows;
        const size_t jobs = DECODER_BLOCK_HIDDEN / DECODER_BLOCK_HEAD * rows;
        a->status[index] = 0;
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
        if (a->av_panel && (rows & 3u) == 0) {
            const size_t groups = jobs / 4;
            for (size_t g = index; g < groups; g += PARTS) {
                const size_t i0 = g * 4;
                const size_t head = i0 / rows;
                const size_t row0 = i0 % rows;
#if defined(DECODER_BLOCK_FIXED_T512_SOFTMAX_OPT) && defined(DECODER_BLOCK_FIXED_T512_SOFTMAX_NATIVE_QF32)
                const size_t at0 = i0 * DECODER_BLOCK_BATCH;
                if (fixed_prefill_softmax_av_pack_4rows(a->scores + at0, a->table, a->entries,
                                                        a->allow_hvx, head, row0, a->av_panel,
                                                        scratch->probability_row)) {
                    a->status[index] = -1;
                    break;
                }
#else
                for (size_t r = 0; r < 4; ++r) {
                    const size_t row = row0 + r;
                    const size_t at = (i0 + r) * DECODER_BLOCK_BATCH;
                    const size_t visible = a->first + row + 1;
#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_OPT
                    if (fixed_prefill_softmax_av_pack(a->scores + at, visible, a->table, a->entries,
                                                      a->allow_hvx, head, row, a->av_panel,
                                                      scratch->probability_row)) {
                        a->status[index] = -1;
                        return;
                    }
#else
                    if (fixed_prefill_softmax(a->scores + at, visible, a->table, a->entries,
                                              a->allow_hvx, scratch->probability_row)) {
                        a->status[index] = -1;
                        return;
                    }
                    fixed_prefill_av_pack_row(scratch->probability_row, head, row, a->av_panel);
#endif
                }
#endif
            }
            return;
        }
#endif
        for (size_t i = index; i < jobs; i += PARTS) {
            const size_t row = i % rows, at = i * DECODER_BLOCK_BATCH;
            const size_t visible = a->first + row + 1;
#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
            if (a->av_panel) {
#ifdef DECODER_BLOCK_FIXED_T512_SOFTMAX_OPT
                if (fixed_prefill_softmax_av_pack(a->scores + at, visible, a->table, a->entries,
                                                  a->allow_hvx, i / rows, row, a->av_panel,
                                                  scratch->probability_row)) {
                    a->status[index] = -1;
                    break;
                }
#else
                if (fixed_prefill_softmax(a->scores + at, visible, a->table, a->entries,
                                          a->allow_hvx, scratch->probability_row)) {
                    a->status[index] = -1;
                    break;
                }
                fixed_prefill_av_pack_row(scratch->probability_row, i / rows, row, a->av_panel);
#endif
                continue;
            }
#endif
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
#ifdef DECODER_BLOCK_FIXED_QK_HEADPAIR
        const size_t heads = DECODER_BLOCK_HIDDEN / DECODER_BLOCK_HEAD;
        const size_t kv_group = DECODER_BLOCK_HIDDEN / DECODER_BLOCK_KV;
        for (size_t head = (size_t)index; head < heads;) {
            const size_t next = head + PARTS;
            if (next < heads && head / kv_group == next / kv_group) {
                fixed_attend_pair(j->attention, head, next, &scratch->attention);
                head += 2 * PARTS;
            } else {
                fixed_attend(j->attention, head, &scratch->attention);
                head += PARTS;
            }
        }
#else
        for (size_t head = (size_t)index; head < DECODER_BLOCK_HIDDEN / DECODER_BLOCK_HEAD; head += PARTS)
            fixed_attend(j->attention, head, &scratch->attention);
#endif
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
        const double multiplier = w->multipliers ? w->multipliers[n] :
                                  (double)w->scales[n] * j->in.scale / j->out.scale;
#ifdef DECODER_BLOCK_FIXED_PROJ_FAST_CODE
        j->y[n] = fixed_product_code_fast(product, w->row_sums[n], j->in.offset, multiplier, j->out);
#else
        j->y[n] = fixed_product_code(product, w->row_sums[n], j->in.offset, multiplier, j->out);
#endif
    }
#else
    fixed_matmul_with_multipliers(w->codes + first * w->width, w->scales + first,
                                  w->multipliers ? w->multipliers + first : NULL, count, w->width, j->x,
                                  j->in, j->out, j->y + first);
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
        p->stack = NULL;
        p->state = 0;
        return -1;
    }
    p->state = 1;
    return 0;
}
#endif

int fixed_projector_busy(const struct fixed_projector *p) {
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
    return p && p->bg_active;
#else
    (void)p;
    return 0;
#endif
}

int fixed_projector_cleanup_pending(const struct fixed_projector *p) {
    if (!p) return 0;
    if (p->cleanup_pending) return 1;
#ifdef FIXED_PROJECTOR_HMX
    if (p->hmx && fixed_prefill_hmx_cleanup_pending(p->hmx)) return 1;
#endif
    return 0;
}

int fixed_projector_destroy(struct fixed_projector *p) {
    if (!p) return 0;
    if (fixed_projector_busy(p)) return -1;
#ifdef FIXED_PROJECTOR_HMX
    if (p->hmx && fixed_prefill_hmx_destroy(p->hmx)) {
        p->cleanup_pending = 1;
        return -1;
    }
    p->hmx = NULL;
    free(p->hmx_input);
    p->hmx_input = NULL;
#endif
#ifdef FIXED_THREADS
    while (p->helpers) {  // Reverse creation order; join must confirm exit before freeing stack/sems.
        struct part *w = p->part[p->helpers];
        int status = 0;
        if (w->state == 1) {
            w->job = NULL;
            w->state = 2;
            qurt_sem_up(&w->start);
        }
        const int jrc = qurt_thread_join(w->id, &status);
#ifndef FIXED_PROJECTOR_MUTATION_IGNORE_JOIN_FAIL
        if (jrc != QURT_EOK && jrc != QURT_ENOTHREAD) {
            p->cleanup_pending = 1;
            return -1;
        }
#else
        (void)jrc;
#endif
        w->state = 0;
        p->helpers--;
        qurt_sem_destroy(&w->done);
        qurt_sem_destroy(&w->start);
        free(w->stack);
        w->stack = NULL;
    }
#endif
    p->cleanup_pending = 0;
    for (int i = PARTS - 1; i >= 0; --i) free(p->part[i]);
    free(p);
    return 0;
}

int fixed_projector_create(struct fixed_projector **out) {
    *out = NULL;
    struct fixed_projector *p = memalign(128, sizeof(*p));
    if (!p) return DECODER_BLOCK_RESOURCE;
    p->helpers = 0;
    p->cleanup_pending = 0;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
    p->bg_active = 0;
#endif
#ifdef FIXED_PROJECTOR_HMX
    p->hmx = NULL;
    p->hmx_input = NULL;
    p->hmx_weights = NULL;
#endif
    int ok = 1;
    for (int i = 0; i < PARTS; ++i) {
        p->part[i] = memalign(128, sizeof(struct part));
        ok &= p->part[i] != NULL;
#ifdef FIXED_THREADS
        if (p->part[i]) {
            p->part[i]->stack = NULL;
            p->part[i]->state = 0;
        }
#endif
    }
#ifdef FIXED_THREADS
    // The calling thread takes part 0.
    for (int i = 1; ok && i < PARTS; ++i) {
        ok = !start_worker(p->part[i], i);
        p->helpers += ok;
    }
#endif
    if (!ok) {
        if (fixed_projector_destroy(p)) {
#ifndef FIXED_PROJECTOR_MUTATION_DROP_FAILED_CREATE_OWNER
            p->cleanup_pending = 1;
            *out = p;
#endif
        }
        return DECODER_BLOCK_RESOURCE;
    }
    *out = p;
    return DECODER_BLOCK_OK;
}

#ifdef FIXED_PROJECTOR_HMX
int fixed_projector_enable_hmx(struct fixed_projector *p, const struct fixed_projection *weights) {
    if (!p || !weights || p->hmx) return DECODER_BLOCK_ARGUMENT;
    if (HMX_MAX_WIDTH > SIZE_MAX / sizeof(*p->hmx_input)) return DECODER_BLOCK_RESOURCE;
    const size_t input_bytes = (size_t)HMX_MAX_WIDTH * sizeof(*p->hmx_input);
    uint16_t *input = memalign(128, input_bytes);
    if (!input) return DECODER_BLOCK_RESOURCE;
    const int8_t *codes[FIXED_PREFILL_OPS];
    int widths[FIXED_PREFILL_OPS], outputs[FIXED_PREFILL_OPS];
    for (int i = 0; i < FIXED_PREFILL_OPS; ++i) {
        if (!weights[i].codes || !weights[i].scales || !weights[i].width || !weights[i].rows ||
            weights[i].width > INT_MAX || weights[i].rows > INT_MAX) {
            free(input);
            return DECODER_BLOCK_ARGUMENT;
        }
        codes[i] = weights[i].codes;
        widths[i] = (int)weights[i].width;
        outputs[i] = (int)weights[i].rows;
    }
    struct fixed_prefill_hmx *hmx = NULL;
    if (fixed_prefill_hmx_create(codes, widths, outputs, FIXED_PREFILL_OPS, &hmx)) {
        free(input);
        p->hmx = hmx;
        return DECODER_BLOCK_RESOURCE;
    }
    p->hmx_input = input;
    p->hmx = hmx;
    p->hmx_weights = weights;
    return DECODER_BLOCK_OK;
}

int fixed_projector_faulted(const struct fixed_projector *p) {
    return p && p->hmx && fixed_prefill_hmx_faulted(p->hmx);
}

int fixed_projector_hmx_lock(struct fixed_projector *p) {
    if (!p || !p->hmx) return DECODER_BLOCK_ARGUMENT;
    if (fixed_projector_faulted(p)) return DECODER_BLOCK_ENGINE_FAULT;
    if (fixed_prefill_hmx_lock(p->hmx))
        return fixed_projector_faulted(p) ? DECODER_BLOCK_ENGINE_FAULT : DECODER_BLOCK_RESOURCE;
    return DECODER_BLOCK_OK;
}

void fixed_projector_hmx_unlock(struct fixed_projector *p) {
    if (p && p->hmx) fixed_prefill_hmx_unlock(p->hmx);
}
#endif

static int dispatch(struct fixed_projector *p, const struct job *job) {
    if (!p || !job || p->cleanup_pending) return -1;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
    if (p->bg_active) return -1;
#endif
#ifdef FIXED_THREADS
    // Published before workers start; each worker updates only its own diagnostic slot.
#if defined(DECODER_BLOCK_FIXED_T512_SWIGLU_LUT_PROFILE) || defined(DECODER_BLOCK_FIXED_T512_RMS_PROFILE)
    diagnostic_threads[0] = qurt_thread_get_id();
    for (int i = 1; i < PARTS; ++i) diagnostic_threads[i] = p->part[i]->id;
#endif
    for (int i = 1; i < PARTS; ++i) {
        p->part[i]->job = job;
        qurt_sem_up(&p->part[i]->start);
    }
    run_part(job, 0, p->part[0]);
    for (int i = 1; i < PARTS; ++i) qurt_sem_down(&p->part[i]->done);
#else
    for (int i = 0; i < PARTS; ++i) run_part(job, i, p->part[i]);
#endif
    return 0;
}

#ifdef DECODER_BLOCK_FIXED_T512_PARALLEL_ROWS
int fixed_pool_prefill_rows(struct fixed_projector *p, size_t rows, enum fixed_prefill_row_op op,
                            const void *context) {
    if (!p || !context || !rows || rows > DECODER_BLOCK_BATCH ||
        op < FIXED_PREFILL_ROWS_REQUANT || op >= FIXED_PREFILL_ROWS_COUNT) return -1;
    int status[PARTS];
    const struct prefill_rows_job work = {op, context, rows, status};
    const struct job job = {.prefill_rows = &work};
    if (dispatch(p, &job)) return -1;
    for (int part = 0; part < PARTS; ++part)
        if (status[part]) return status[part];
    return 0;
}
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
int fixed_pool_bg_begin(struct fixed_projector *p, int bg_op, const void *context) {
    if (!p || !context || p->bg_active || p->cleanup_pending || PARTS < 2) return -1;
    if (bg_op != FIXED_BG_OP_PROJ_PIPE
#ifdef DECODER_BLOCK_FIXED_T512_QK_PIPELINE
        && bg_op != FIXED_BG_OP_QK_PIPE
#endif
        ) return -1;
#ifdef FIXED_THREADS
    if (p->helpers != PARTS - 1) return -1;
#endif
    memset(&p->bg_job, 0, sizeof(p->bg_job));
    memset(p->bg_status, 0, sizeof(p->bg_status));
    p->bg_job.bg_op = bg_op;
    p->bg_job.bg_context = context;
    p->bg_job.bg_status = p->bg_status;
    p->bg_active = 1;
#ifdef FIXED_THREADS
    for (int i = 1; i < PARTS; ++i) {
        p->part[i]->job = &p->bg_job;
        qurt_sem_up(&p->part[i]->start);
    }
#endif
    return 0;
}

int fixed_pool_bg_join(struct fixed_projector *p) {
    if (!p || !p->bg_active) return -1;
#ifdef FIXED_THREADS
    for (int i = 1; i < PARTS; ++i) qurt_sem_down(&p->part[i]->done);
#else
    for (int i = 1; i < PARTS; ++i) run_part(&p->bg_job, i, p->part[i]);
#endif
    p->bg_active = 0;
    for (int i = 1; i < PARTS; ++i)
        if (p->bg_status[i]) return p->bg_status[i];
    return 0;
}
#endif
#endif

int fixed_project(struct fixed_projector *p, const struct fixed_projection *w, const uint16_t *x,
                  struct fixed_encoding in, struct fixed_encoding out, uint16_t *y) {
    if (!p || !w || !x || !y) return DECODER_BLOCK_ARGUMENT;
#ifdef DECODER_BLOCK_FIXED_T512_PROJ_PIPELINE
    if (p->bg_active) return DECODER_BLOCK_RESOURCE;
#endif
#ifdef FIXED_PROJECTOR_HMX
    if (p->hmx) {
        if (w->width > HMX_MAX_WIDTH) return DECODER_BLOCK_ARGUMENT;
        size_t op = 0;
        while (op < FIXED_PREFILL_OPS && p->hmx_weights[op].codes != w->codes) ++op;
        if (op == FIXED_PREFILL_OPS) return DECODER_BLOCK_ARGUMENT;
        if (fixed_prefill_hmx_width(p->hmx, (int)op) != (int)w->width ||
            fixed_prefill_hmx_outputs(p->hmx, (int)op) != (int)w->rows)
            return DECODER_BLOCK_ARGUMENT;
        const size_t input_bytes = (size_t)w->width * sizeof(*x);
        memcpy(p->hmx_input, x, input_bytes);
        const int64_t *sums = NULL;
        const int status = fixed_prefill_hmx_project(p->hmx, (int)op, p->hmx_input,
                                                      1, &sums);
        if (status || !sums) return DECODER_BLOCK_RESOURCE;
        const int32_t *row_sums = fixed_prefill_hmx_row_sums(p->hmx, (int)op);
        if (!row_sums)
            return DECODER_BLOCK_FORMAT;
        for (size_t n = 0; n < w->rows; ++n) {
            const double multiplier = w->multipliers ? w->multipliers[n] :
                                      (double)w->scales[n] * in.scale / out.scale;
            y[n] = fixed_product_code(sums[n], row_sums[n], in.offset, multiplier, out);
        }
        return DECODER_BLOCK_OK;
    }
#endif
    for (size_t k = 0; k < w->width; ++k) p->centered[k] = (int16_t)((int32_t)x[k] - 32768);
    const struct job job = {.w = w, .x = x, .centered = p->centered, .in = in, .out = out, .y = y, .sum = p->sum};
    return dispatch(p, &job) ? DECODER_BLOCK_RESOURCE : DECODER_BLOCK_OK;
}

int fixed_pool_attend(struct fixed_projector *p, const struct fixed_attention *a) {
    const struct job job = {.attention = a};
    if (dispatch(p, &job)) return -1;
#ifdef DECODER_BLOCK_PROFILE
    // Workers only write their own scratch. Initializing the totals is part of FIXED_START.
    for (int part = 0; part < PARTS; ++part)
        for (int i = 0; i < FIXED_ATTENTION_TICKS; ++i)
            fixed_ticks[FIXED_SEG_QK_WORK + i] += p->part[part]->attention.ticks[i];
#endif
    return 0;
}

int fixed_pool_swiglu(struct fixed_projector *p, const struct fixed_ffn *f) {
    const struct job job = {.ffn = f};
    return dispatch(p, &job);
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
        .scores = scores, .table = table, .probability = probability, .entries = entries,
        .rows = rows, .first = first, .allow_hvx = allow_hvx, .status = status
    };
    const struct job j = {.prefill_softmax = &softmax};
    if (dispatch(p, &j)) return -1;
    for (int part = 0; part < PARTS; ++part)
        if (status[part]) return status[part];
    return 0;
}

#ifdef DECODER_BLOCK_FIXED_T512_AV_PANEL
int fixed_pool_prefill_softmax_av_panel(struct fixed_projector *p, const uint16_t *scores,
                                         const uint16_t *table, size_t entries, int allow_hvx,
                                         const struct fixed_av_panel *panel) {
    if (!p || !scores || !table || !panel || !panel->bytes || !panel->sums ||
        ((uintptr_t)panel->bytes & 127) || panel->first % FIXED_AV_PANEL_ROWS ||
        panel->first > DECODER_BLOCK_BATCH - FIXED_AV_PANEL_ROWS ||
        !entries || entries > 65536 || table[0] != 32768 ||
        (entries <= 65535 && table[entries - 1])) return -1;
    int status[PARTS];
    const struct prefill_softmax_job softmax = {
        .scores = scores, .table = table, .entries = entries, .rows = FIXED_AV_PANEL_ROWS,
        .first = panel->first, .allow_hvx = allow_hvx, .status = status, .av_panel = panel
    };
    const struct job job = {.prefill_softmax = &softmax};
    if (dispatch(p, &job)) return -1;
    for (int part = 0; part < PARTS; ++part)
        if (status[part]) return status[part];
    return 0;
}

#endif
#endif
