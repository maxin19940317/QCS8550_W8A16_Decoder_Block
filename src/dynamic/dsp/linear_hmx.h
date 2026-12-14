// DECODER_BLOCK_HMX builds: the exact projection sums on the v73 HMX unit through the HexKL micro API.
#ifndef QCS_DECODER_BLOCK_LINEAR_HMX_H
#define QCS_DECODER_BLOCK_LINEAR_HMX_H
#include <stdint.h>

enum { DECODER_HMX_ROWS = 64, DECODER_HMX_MAX_K = 4864, DECODER_HMX_MAX_N = 4864, DECODER_HMX_MAX_OPS = 7 };

struct decoder_hmx;

// Takes VTCM and the HMX power vote and lays out every [n][k] INT8 weight for HMX once.
// n is a multiple of 32, k a multiple of 128. Returns 0 on success.
int decoder_hmx_create(const int8_t *const *w, const int *width, const int *count, int ops, struct decoder_hmx **out);
void decoder_hmx_destroy(struct decoder_hmx *h);
// The HMX lock brackets one block call. Returns 0 on success.
int decoder_hmx_lock(struct decoder_hmx *h);
void decoder_hmx_unlock(struct decoder_hmx *h);
// S[t][n] = sum_k w[n][k] * aq[t][k] for 1 <= tokens <= DECODER_HMX_ROWS; aq is [t][k] and 128-byte
// aligned. On success the planes are [tokens][count] until the next call. If NARROW is requested
// and the weight bound proves it safe, *sum is NULL and the INT32 plane is the complete result.
// REUSE_PACK requires the immediately preceding projection to have used the same unchanged aq, K and tokens.
enum { DECODER_HMX_REUSE_PACK = 1, DECODER_HMX_NARROW = 2 };
int decoder_hmx_dot(struct decoder_hmx *h, int op, const int16_t *aq, int tokens, unsigned options,
                    const int64_t **sum);
#ifdef DECODER_BLOCK_FFN_HMX_TILE_FUSION
// Begin packs the activation once. next returns one alternating gate/up output tile as compact [tokens][32] sums:
// 0 = tile available, 1 = complete, -1 = HMX/resource error. end must be called after success or failure.
int decoder_hmx_gate_up_begin(struct decoder_hmx *h, int gate_op, int up_op, const int16_t *aq, int tokens);
int decoder_hmx_gate_up_next(struct decoder_hmx *h, int *output_offset, const int64_t **gate_sums,
                             const int64_t **up_sums, const int32_t **gate_sums32,
                             const int32_t **up_sums32, const uint8_t **gate_narrow_safe,
                             const uint8_t **up_narrow_safe);
void decoder_hmx_gate_up_end(struct decoder_hmx *h);
#endif
// The same sums as an INT32 plane ([tokens][count], 128-byte aligned) when every value of the last call
// fits INT32, or NULL when one does not. Valid until the next call.
const int32_t *decoder_hmx_sums_int32(const struct decoder_hmx *h);
#ifdef DECODER_BLOCK_T512_QK16_ENABLED
// Query is [64][896]; key is the original staged FP32 cache. first is a multiple of 64.
// Returns [14][64][512] scores. Only a query's causal prefix may be consumed.
int decoder_hmx_qk16(struct decoder_hmx *h, const float *query, const float *key, unsigned first,
                     float **scores);
#ifdef DECODER_BLOCK_T512_AV16_ENABLED
// The cache is rebuilt from staged FP32 values in each empty-KV T512 call.
int decoder_hmx_av16_values(struct decoder_hmx *h, const float *value, unsigned first,
                            const int16_t **codes, const float **scales);
#endif
#ifdef DECODER_BLOCK_T512_AV16_HMX
float *decoder_hmx_av16_sums(struct decoder_hmx *h);
uint16_t *decoder_hmx_av16_probability(struct decoder_hmx *h);
int decoder_hmx_av16_prefix(struct decoder_hmx *h, unsigned first, float *attention);
int decoder_hmx_av16(struct decoder_hmx *h, unsigned first, const float *value, float *attention);
#ifdef DECODER_BLOCK_T512_AV16_TIMING
enum { DECODER_AV16_V_QUANT, DECODER_AV16_V_PACK, DECODER_AV16_P_PACK,
       DECODER_AV16_HMX, DECODER_AV16_RESTORE, DECODER_AV16_TAIL,
       DECODER_AV16_DIVIDE, DECODER_AV16_STAGES };
void decoder_hmx_av16_reset_ticks(struct decoder_hmx *h);
const uint64_t *decoder_hmx_av16_ticks(const struct decoder_hmx *h);
#endif
#endif
#ifdef DECODER_BLOCK_T512_QK16_AB
enum { DECODER_HMX_QK_KEY, DECODER_HMX_QK_QUERY, DECODER_HMX_QK_CORE, DECODER_HMX_QK_RESTORE, DECODER_HMX_QK_STAGES };
const uint64_t *decoder_hmx_qk16_ticks(const struct decoder_hmx *h);
#endif
#endif
#ifdef DECODER_BLOCK_PROFILE
// Exclusive qtimer ticks of the last decoder_hmx_dot call: activation pack, weight move into VTCM,
// accumulator clears, HMX matrix products, accumulator readback and merge. Valid until the next call.
struct decoder_hmx_ticks { uint64_t pack, move, clear, hmx, readback; };
const struct decoder_hmx_ticks *decoder_hmx_last_ticks(const struct decoder_hmx *h);
#endif
#endif
