#ifndef DECODER_BLOCK_LINEAR_HVX_H
#define DECODER_BLOCK_LINEAR_HVX_H
#include <stddef.h>
#include <stdint.h>
// 计算 S[n] = Σ_k w[n][k]·aq[k]（精确 INT64）。K % 128 == 0；lo/hi 为各 K 字节的暂存；pf != 0 时启用 L2 预取。
// vred != 0：每 4 个输出成批归约；0：逐输出归约。两者结果相同。
// pf：0 不预取；1 预取随后 4 行（不越过本次 N）；>= 4096 为预取距离（字节，128 的倍数），预取不越过 wend。
void decoder_linear_dot(const int8_t *w, const int16_t *aq, int K, int N, uint8_t *lo, int8_t *hi, int64_t *S, int pf, int vred, const int8_t *wend);
// 将 [p, p+bytes) 预取到 L2（bytes 为 128 的倍数）。
void decoder_linear_prefetch(const void *p, size_t bytes);
#endif
