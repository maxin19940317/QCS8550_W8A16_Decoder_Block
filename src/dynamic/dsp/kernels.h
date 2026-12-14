// Shared declarations for the decoder block quantization and scaling kernels.
// 布局（探针 ABI，harness 侧一次性重排，不属被计成本）：每个 480 元素段补零到 512（4 个 128 元素块）；
//   权重 w[n][j][512] int8，激活 a[j][512] int16，段起点 128 字节对齐；补零保证点积精确。
#ifndef DECODER_BLOCK_PROBE_H
#define DECODER_BLOCK_PROBE_H
#include <stddef.h>
#include <stdint.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#define PROBE_SEG_PAD 512   // 每段补零后的元素数（4 个 128 元素块）
#define PROBE_SEG_BLK 4

// 单段点积（禁止内联、独立编译单元 p_segdot.c；P-DOT 与 P-SEG 共用，动态归因边界）。
// 返回 32 个 INT32 lane 的未归约累加向量：Σ_lane = Σ_k w[k]·a[k]（段内精确，|和| ≤ nblk·128·127·32768 < 2^31 对本探针配置成立）。
__attribute__((noinline)) HVX_Vector seg_dot_p1(const int8_t *w, const int16_t *a, int nblk);  // 字节拆分 vrmpy
__attribute__((noinline)) HVX_Vector seg_dot_p2(const int8_t *w, const int16_t *a, int nblk);  // vunpack + vdmpy
// 空函数（同签名，返回未定义向量），其差分即驱动调用开销 E。
__attribute__((noinline)) HVX_Vector seg_dot_empty(const int8_t *w, const int16_t *a, int nblk);

// P-DOT：调用一次 seg_dot 并把 lane 向量存入 out（32 个 int32，128 字节对齐）。
void p_dot_p1(const int8_t *w, const int16_t *a, int nblk, int32_t *out);
void p_dot_p2(const int8_t *w, const int16_t *a, int nblk, int32_t *out);

// P-SEG：N 个输出，各 s 段，每段一次 seg_dot（nblk = PROBE_SEG_BLK），段间精确合并为 INT64 S[n]。
// 变体 Mx_Py：合并策略 x（1 水平归约树 + 标量 INT64 加；2 向量双字加进位；3 存 lane 后标量 32 项 INT64 求和）×点积路径 y。
typedef void (*p_seg_fn)(const int8_t *w, const int16_t *a, int s, int n_out, int64_t *S);
void p_seg_m1_p1(const int8_t *w, const int16_t *a, int s, int n_out, int64_t *S);
void p_seg_m1_p2(const int8_t *w, const int16_t *a, int s, int n_out, int64_t *S);
void p_seg_m2_p1(const int8_t *w, const int16_t *a, int s, int n_out, int64_t *S);
void p_seg_m2_p2(const int8_t *w, const int16_t *a, int s, int n_out, int64_t *S);
void p_seg_m3_p1(const int8_t *w, const int16_t *a, int s, int n_out, int64_t *S);
void p_seg_m3_p2(const int8_t *w, const int16_t *a, int s, int n_out, int64_t *S);

// P-TAIL：每输出元素 t1=(FP32)S（一次转换）、p1=d·a_scale、y=t1·p1（两次独立 FP32 乘，禁止 FMA）。
void decoder_scale_output(const int64_t *S, const float *d, float a_scale, int n_out, float *y);
// P-TAIL 精确 HVX 变体：读 INT32 和面，与标量路径逐位一致；返回 1 表示存在非有限输出。
int decoder_scale_output_hvx(const int32_t *S, const float *d, float a_scale, int n_out, float *y);
// 精确残差相加 y[i] += r[i]，与标量循环逐位一致。返回 1 表示有输出非有限，0 表示全部有限，
// -1 表示有输入非有限（此时未写入任何元素，调用方须改走标量循环）。n 为 32 的倍数且两缓冲 128 字节对齐。
int decoder_residual_add_hvx(float *y, const float *r, int n);
// P-AMAX：一行 K 个 FP32 的绝对值最大值，返回其 binary32 位；含非有限值返回 0xFFFFFFFF。K%32==0，x 128 字节对齐。
uint32_t decoder_quant_amax(const float *x, int K);
// P-QNT：量化第二遍，输入预先给定的 amax 位；Q1=HVX（qf32 乘），Q2=标量 C + roundf。aq 128 字节对齐。
void decoder_quantize_values_hvx(const float *x, uint32_t amax_bits, int K, int16_t *aq, float *a_scale);
void decoder_quantize_values(const float *x, uint32_t amax_bits, int K, int16_t *aq, float *a_scale);
// P-QNT 精确 HVX 变体：整数域定点乘，与标量路径逐位一致（不过 qf32）。aq 128 字节对齐。
void decoder_quantize_values_exact_hvx(const float *x, uint32_t amax_bits, int K, int16_t *aq, float *a_scale);
// 生产调用点：默认走标量路径；-DDECODER_BLOCK_QNT_EXACT 显式选精确 HVX 变体（两者逐位一致）。
#ifdef DECODER_BLOCK_QNT_EXACT
#define DECODER_BLOCK_QNT_VALUES decoder_quantize_values_exact_hvx
#else
#define DECODER_BLOCK_QNT_VALUES decoder_quantize_values
#endif
// 仅核对取整阶段（p 为 harness 用标量 IEEE 乘算好并限幅的乘积）；不属预算候选。
void decoder_quantize_round(const float *p, int K, int16_t *aq);

// E 函数（p_empty.c）：各探针的同签名空函数。
void p_dot_empty(const int8_t *w, const int16_t *a, int nblk, int32_t *out);
void p_seg_empty(const int8_t *w, const int16_t *a, int s, int n_out, int64_t *S);
void decoder_scale_output_empty(const int64_t *S, const float *d, float a_scale, int n_out, float *y);
uint32_t decoder_quant_amax_empty(const float *x, int K);
void p_qnt_empty(const float *x, uint32_t amax_bits, int K, int16_t *aq, float *a_scale);
#endif
