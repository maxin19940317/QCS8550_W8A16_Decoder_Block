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
// aligned. Returns the sums as [tokens][count], valid until the next call, or NULL on failure.
const int64_t *decoder_hmx_dot(struct decoder_hmx *h, int op, const int16_t *aq, int tokens);
#endif
