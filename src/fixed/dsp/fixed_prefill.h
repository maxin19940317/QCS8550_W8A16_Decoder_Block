// Native fixed-encoding T512 prefill. The caller owns the final block commit.
#ifndef DECODER_BLOCK_FIXED_PREFILL_H
#define DECODER_BLOCK_FIXED_PREFILL_H

#include "fixed_prefill_hmx.h"
#include "fixed_project.h"

#include <stddef.h>
#include <stdint.h>

#define FIXED_T512_DUMP_RMS1 1
#define FIXED_T512_DUMP_Q 2
#define FIXED_T512_DUMP_K 3
#define FIXED_T512_DUMP_V 4
#define FIXED_T512_DUMP_Q_ROPE 5
#define FIXED_T512_DUMP_K_OUT 6
#define FIXED_T512_DUMP_QK 7
#define FIXED_T512_DUMP_ATTENTION_PROBS 8
#define FIXED_T512_DUMP_AV 9
#define FIXED_T512_DUMP_O 10
#define FIXED_T512_DUMP_RESIDUAL1 11
#define FIXED_T512_DUMP_RMS2 12
#define FIXED_T512_DUMP_GATE 13
#define FIXED_T512_DUMP_UP 14
#define FIXED_T512_DUMP_SILU_PRODUCT 15
#define FIXED_T512_DUMP_DOWN 16
#define FIXED_T512_DUMP_HIDDEN_OUT 17

#ifdef DECODER_BLOCK_FIXED_T512_DUMP
#if DECODER_BLOCK_FIXED_T512_DUMP < FIXED_T512_DUMP_RMS1 || DECODER_BLOCK_FIXED_T512_DUMP > FIXED_T512_DUMP_HIDDEN_OUT
#error "DECODER_BLOCK_FIXED_T512_DUMP must select one of the 17 fixed T512 tensors"
#endif
#if DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_K || DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_V || \
    DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_K_OUT
#define FIXED_T512_DUMP_CODES (512u * 128u)
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_QK || \
      DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_ATTENTION_PROBS
#define FIXED_T512_DUMP_CODES (14u * 512u * 512u)
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_GATE || \
      DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_UP || \
      DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_SILU_PRODUCT
#define FIXED_T512_DUMP_CODES (512u * 4864u)
#else
#define FIXED_T512_DUMP_CODES (512u * 896u)
#endif

#if DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_RMS1
#define FIXED_T512_DUMP_NAME "rms1"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_Q
#define FIXED_T512_DUMP_NAME "q"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_K
#define FIXED_T512_DUMP_NAME "k"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_V
#define FIXED_T512_DUMP_NAME "v"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_Q_ROPE
#define FIXED_T512_DUMP_NAME "q_rope"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_K_OUT
#define FIXED_T512_DUMP_NAME "k_out"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_QK
#define FIXED_T512_DUMP_NAME "qk"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_ATTENTION_PROBS
#define FIXED_T512_DUMP_NAME "attention_probs"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_AV
#define FIXED_T512_DUMP_NAME "av"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_O
#define FIXED_T512_DUMP_NAME "o"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_RESIDUAL1
#define FIXED_T512_DUMP_NAME "residual1"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_RMS2
#define FIXED_T512_DUMP_NAME "rms2"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_GATE
#define FIXED_T512_DUMP_NAME "gate"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_UP
#define FIXED_T512_DUMP_NAME "up"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_SILU_PRODUCT
#define FIXED_T512_DUMP_NAME "silu_product"
#elif DECODER_BLOCK_FIXED_T512_DUMP == FIXED_T512_DUMP_DOWN
#define FIXED_T512_DUMP_NAME "down"
#else
#define FIXED_T512_DUMP_NAME "hidden_out"
#endif
#endif

enum fixed_prefill_tensor {
    FIXED_PREFILL_HIDDEN_IN,
    FIXED_PREFILL_RMS1,
    FIXED_PREFILL_Q_MATMUL_SPLIT,
    FIXED_PREFILL_Q_CODE,
    FIXED_PREFILL_K_MATMUL_SPLIT,
    FIXED_PREFILL_K_CODE,
    FIXED_PREFILL_V_MATMUL_SPLIT,
    FIXED_PREFILL_V_CODE,
    FIXED_PREFILL_V_OUT,
    FIXED_PREFILL_Q_ROPE_SWAP,
    FIXED_PREFILL_Q_ROPE_SIGNED,
    FIXED_PREFILL_Q_ROPE_COS,
    FIXED_PREFILL_Q_ROPE_SIN,
    FIXED_PREFILL_Q_ROPE,
    FIXED_PREFILL_K_ROPE_SWAP,
    FIXED_PREFILL_K_ROPE_SIGNED,
    FIXED_PREFILL_K_ROPE_COS,
    FIXED_PREFILL_K_ROPE_SIN,
    FIXED_PREFILL_K_OUT,
    FIXED_PREFILL_QK,
    FIXED_PREFILL_ATTENTION_SCALE,
    FIXED_PREFILL_SCALED_QK,
    FIXED_PREFILL_SCALED_QK_NFC,
    FIXED_PREFILL_MASK,
    FIXED_PREFILL_MASK_NFC,
    FIXED_PREFILL_MASKED_QK,
    FIXED_PREFILL_MASKED_QK_NCF,
    FIXED_PREFILL_ATTENTION_PROBS,
    FIXED_PREFILL_AV,
    FIXED_PREFILL_O_IN_2D,
    FIXED_PREFILL_O_CODE,
    FIXED_PREFILL_RESIDUAL1,
    FIXED_PREFILL_RMS2,
    FIXED_PREFILL_GATE_CODE,
    FIXED_PREFILL_UP_CODE,
    FIXED_PREFILL_GATE_SIGMOID,
    FIXED_PREFILL_SILU,
    FIXED_PREFILL_SILU_PRODUCT,
    FIXED_PREFILL_DOWN_CODE,
    FIXED_PREFILL_HIDDEN_OUT,
    FIXED_PREFILL_COS,
    FIXED_PREFILL_SIN,
    FIXED_PREFILL_TENSOR_COUNT,
};

struct fixed_prefill_config {
    const struct fixed_projection *weights;
    struct fixed_encoding tensor[FIXED_PREFILL_TENSOR_COUNT];
    const float *gamma1, *gamma2, *bias1, *bias2, *rope_sign;
    const uint16_t *q_bias, *k_bias, *v_bias, *cos, *sin;
    struct fixed_encoding q_bias_encoding, k_bias_encoding, v_bias_encoding;
    struct fixed_encoding k8, v8;
    uint16_t attention_scale_code;
    float epsilon;
};

struct fixed_prefill;
int fixed_prefill_create(const struct fixed_prefill_config *config, struct fixed_prefill **out);
void fixed_prefill_destroy(struct fixed_prefill *prefill);
int fixed_prefill_run(struct fixed_prefill *prefill, const float *hidden,
                      uint16_t *hidden_stage, uint16_t *key_stage, uint16_t *value_stage);
#ifdef DECODER_BLOCK_FIXED_T512_DUMP
const uint16_t *fixed_prefill_dump(const struct fixed_prefill *prefill, size_t *count);
#endif

enum fixed_prefill_stage {
    FIXED_PREFILL_STAGE_ENCODE,
    FIXED_PREFILL_STAGE_RMS1,
    FIXED_PREFILL_STAGE_QKV,
    FIXED_PREFILL_STAGE_ROPE,
    FIXED_PREFILL_STAGE_QK,
    FIXED_PREFILL_STAGE_SOFTMAX,
    FIXED_PREFILL_STAGE_AV,
    FIXED_PREFILL_STAGE_O,
    FIXED_PREFILL_STAGE_RESIDUAL1,
    FIXED_PREFILL_STAGE_RMS2,
    FIXED_PREFILL_STAGE_GATE_UP,
    FIXED_PREFILL_STAGE_SWIGLU,
    FIXED_PREFILL_STAGE_DOWN,
    FIXED_PREFILL_STAGE_RESIDUAL2,
    FIXED_PREFILL_STAGE_COUNT,
};
#ifdef FIXED_PREFILL_TEST_HOOKS
enum { FIXED_PREFILL_CREATE_STEPS = 25 };
void fixed_prefill_test_reset(void);
void fixed_prefill_fail_allocation_at(int step);
int fixed_prefill_live_allocations(void);
int fixed_prefill_reverse_cleanup_ok(void);
void fixed_prefill_test_fail_stage(int tile, int stage);
size_t fixed_prefill_test_trace_count(void);
int fixed_prefill_test_trace_tile(size_t index);
int fixed_prefill_test_trace_stage(size_t index);
#endif

#endif
