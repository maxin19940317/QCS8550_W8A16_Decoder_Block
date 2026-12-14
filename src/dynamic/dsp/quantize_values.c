// P-QNT：逐 token 量化第二遍（A16_ACT_V2 §2）。输入为 x[K] 与预先给定的 amax 位（不在函数内归约）。
//   d = amax/32767.0f，id = 1/d；d==0 或 id 非有限 → 全零行（a_scale = 0）；
//   v = x·id（fp32 乘），在 fp32 限幅到 [-32767, 32767]，a_q = roundf(v)（半值远离零）。
// 变体：Q1 = HVX（qf32 乘 + 转 sf + 限幅 + 整数域半值远离零取整 + 符号恢复）；Q2 = 标量 C（fp32 乘 + roundf 库函数）。
// Q1 取整不用 |v|+0.5 再截断：0x3effffff 在 IEEE FP32 中 +0.5 会舍入为 1.0，而 roundf 应为 0（负责人 2026-12-02 指出）；
// 实测 qf32 的加减法也不是 IEEE（0.5+0.5 经 qf32→sf 得 1.00000012），所以取整改在整数域按位完成，不依赖任何 qf32 运算。
// Q1 仍是实验变体：其乘法走 qf32，实测与标量 IEEE 乘在 40.7% 的随机乘积上位不同，不能断言逐位一致。
// 负向核对变体（仅回归用）：-DQNT_MUT=1 半值向下（half-1）；-DQNT_MUT=2 省略符号恢复。
// 行级判定与除法属每行常数项，进入截距、不进斜率。K 为 32 的倍数，x、aq 128 字节对齐。
#include <math.h>
#include <string.h>
#include "exact_fp32.h"
#include "kernels.h"

static inline float bits2f(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static inline uint32_t f2bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

// 行级准备：返回 0 为正常行并给出 id；返回 1 为全零行（a_scale 已置 0，aq 已清零）。
static int decoder_quant_prepare_row(uint32_t amax_bits, int K, int16_t *aq, float *a_scale, float *id_out) {
    const float amax = bits2f(amax_bits);
    const float d = amax / 32767.0f;
    const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
    if (d == 0.0f || (f2bits(id) & 0x7F800000u) == 0x7F800000u) {
        for (int i = 0; i < K; i++) aq[i] = 0;
        *a_scale = 0.0f;
        return 1;
    }
    *a_scale = d;
    *id_out = id;
    return 0;
}

// 整数域半值远离零取整 + 符号恢复：输入为已限幅的 sf 向量 p，输出 32 个 int32 lane（不经任何 qf32 运算，可单独核对）。
static inline HVX_Vector rnd_vec(HVX_Vector p) {
    const HVX_Vector absmask = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector mantmask = Q6_V_vsplat_R(0x007FFFFF);
    const HVX_Vector implicit = Q6_V_vsplat_R(0x00800000);
    const HVX_Vector c150 = Q6_V_vsplat_R(150);
    const HVX_Vector c31 = Q6_V_vsplat_R(31);
    const HVX_Vector one = Q6_V_vsplat_R(1);
    const HVX_Vector zero = Q6_V_vzero();
    // |p| = M·2^(ef-150)，M 为含隐含位的 24 位尾数，r = (M + 2^(sh-1)) >> sh，sh = 150-ef（钳到 31；零/次正规时 ef=0 → 结果 0）。
    HVX_Vector bits = Q6_V_vand_VV(p, absmask);
    HVX_Vector ef = Q6_Vuw_vlsr_VuwR(bits, 23);
    HVX_Vector sh = Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(c150, ef), c31);
    HVX_Vector mant = Q6_V_vor_VV(Q6_V_vand_VV(bits, mantmask), implicit);
    HVX_Vector half = Q6_Vw_vasl_VwVw(one, Q6_Vw_vsub_VwVw(sh, one));
#if defined(QNT_MUT) && QNT_MUT == 1
    half = Q6_Vw_vsub_VwVw(half, one);                // 变异：半值向下（half-1）
#endif
    HVX_Vector r = Q6_Vw_vlsr_VwVw(Q6_Vw_vadd_VwVw(mant, half), sh);
    HVX_VectorPred neg = Q6_Q_vcmp_gt_VwVw(zero, p);   // p 的位模式为负整数 ⇔ 符号位置位
#if defined(QNT_MUT) && QNT_MUT == 2
    (void)neg;
    return r;                                         // 变异：省略符号恢复
#else
    return Q6_V_vmux_QVV(neg, Q6_Vw_vsub_VwVw(zero, r), r);
#endif
}

void decoder_quantize_values_hvx(const float *x, uint32_t amax_bits, int K, int16_t *aq, float *a_scale) {
    float id;
    if (decoder_quant_prepare_row(amax_bits, K, aq, a_scale, &id)) return;
    const HVX_Vector vid = Q6_V_vsplat_R((int)f2bits(id));
    const HVX_Vector lim = Q6_V_vsplat_R((int)f2bits(32767.0f));
    const HVX_Vector nlim = Q6_V_vsplat_R((int)f2bits(-32767.0f));
    const HVX_Vector *px = (const HVX_Vector *)x;
    HVX_Vector *pq = (HVX_Vector *)aq;
    for (int i = 0; i < K / 64; i++) {
        HVX_Vector w[2];
        for (int h = 0; h < 2; h++) {
            HVX_Vector xv = px[2 * i + h];
            // 乘积经 qf32：v73 无 IEEE vmpy(sf)，qf32 乘与标量 IEEE 乘并不位相同（见 qf32_check_result.txt），此变体因此只是实验变体
            HVX_Vector p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv, vid));
            p = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(p, lim), nlim);
            w[h] = rnd_vec(p);
        }
#if defined(QNT_MUT) && QNT_MUT == 4
        pq[i] = Q6_Vh_vpack_VwVw_sat(w[0], w[1]);   // 负向核对变异：打包顺序颠倒
#else
        pq[i] = Q6_Vh_vpack_VwVw_sat(w[1], w[0]);   // 低 32 个半字取 w[0]，高 32 个取 w[1]
#endif
    }
}

// 仅用于核对取整阶段：输入为已按 IEEE 算好并限幅的乘积 p[K]（harness 用标量 sfmpy 产生），不含 qf32 运算。
void decoder_quantize_round(const float *p, int K, int16_t *aq) {
    const HVX_Vector *pp = (const HVX_Vector *)p;
    HVX_Vector *pq = (HVX_Vector *)aq;
    for (int i = 0; i < K / 64; i++) pq[i] = Q6_Vh_vpack_VwVw_sat(rnd_vec(pp[2 * i + 1]), rnd_vec(pp[2 * i]));
}

// 精确 HVX 变体（Q3）：整数域定点乘，与上面的标量 IEEE FP32 路径逐位一致。
//   标量路径：v = x*id（一次 IEEE FP32 乘，RNE），限幅 ±32767，roundf（半值远离零）。
//   本变体：把 x 与 id 分解为 24 位有效数，在整数域求 48 位精确乘积，再按 IEEE RNE（guard /
//   sticky / tie-to-even）舍入到 24 位有效数，得到与标量路径相同的乘积值，最后在整数域做
//   半值远离零取整与限幅。乘积由 exact_fp32.h 的整数域精确乘给出（不过 qf32），因此与标量路径逐位一致。
//   零输入与乘积下溢由该原语返回 ±0；次正规输入的结果可能非零，整行回退标量路径。
//   限幅与取整可交换（限幅界是整数），故先限幅后取整与标量路径等价。
//   sticky 不设负向变异：乘积不超过 2^15 使 ef <= 142，最终取整的 .5 边界在有效数空间恒为偶数，
//   省略 sticky 与省略 tie-to-even 最低位只在有效数为奇数时同时生效，而那正是边界减一的位置，
//   两者给出同一个整数，故 sticky 对 int16 输出不可观测。
// 负向核对变体见 exact_fp32.h（=1 省略 tie-to-even 最低位，=2 指数偏移错一位）。
void decoder_quantize_values_exact_hvx(const float *x, uint32_t amax_bits, int K, int16_t *aq, float *a_scale) {
    float id;
    if (decoder_quant_prepare_row(amax_bits, K, aq, a_scale, &id)) return;
    const uint32_t id_bits = f2bits(id);
    const int eid = (int)((id_bits >> 23) & 0xFFu);
    if (eid == 0 || eid == 255) {  // id 恒为正的正规数；防御性回退
        decoder_quantize_values(x, amax_bits, K, aq, a_scale);
        return;
    }
    const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1);
    const HVX_Vector absmask = Q6_V_vsplat_R(0x7FFFFFFF), expmask = Q6_V_vsplat_R(0xFF);
    const HVX_Vector s23 = Q6_V_vsplat_R(23);
    const HVX_Vector lim = Q6_V_vsplat_R((int)f2bits(32767.0f)), nlim = Q6_V_vsplat_R((int)f2bits(-32767.0f));
    const HVX_Vector vid = Q6_V_vsplat_R((int)id_bits);
    const HVX_Vector *px = (const HVX_Vector *)x;
    HVX_Vector *pq = (HVX_Vector *)aq;
    HVX_Vector subnormal = zero;
    for (int i = 0; i < K / 64; i++) {
        HVX_Vector w[2];
        for (int h = 0; h < 2; h++) {
            const HVX_Vector xv = px[2 * i + h];
            const HVX_Vector absbits = Q6_V_vand_VV(xv, absmask);
            const HVX_Vector ex = Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(absbits, s23), expmask);
            subnormal = Q6_V_vor_VV(subnormal, Q6_V_vand_VV(
                Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ex, zero), one, zero),
                Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(absbits, zero), one, zero)));
            const HVX_Vector p = decoder_exact_mul_sf(xv, vid);
            w[h] = rnd_vec(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(p, lim), nlim));
        }
        pq[i] = Q6_Vh_vpack_VwVw_sat(w[1], w[0]);  // 低 32 个半字取 w[0]，高 32 个取 w[1]
    }
    int32_t probe[32] __attribute__((aligned(128)));
    *(HVX_Vector *)probe = subnormal;
    int any = 0;
    for (int i = 0; i < 32; i++) any |= probe[i];
    if (any) decoder_quantize_values(x, amax_bits, K, aq, a_scale);  // 次正规输入整行回退
}

void decoder_quantize_values(const float *x, uint32_t amax_bits, int K, int16_t *aq, float *a_scale) {
    float id;
    if (decoder_quant_prepare_row(amax_bits, K, aq, a_scale, &id)) return;
    for (int i = 0; i < K; i++) {
        float v = x[i] * id;
        if (v > 32767.0f) v = 32767.0f;
        if (v < -32767.0f) v = -32767.0f;
#if defined(QNT_MUT) && QNT_MUT == 3
        aq[i] = (int16_t)v;   // 负向核对变异：截断代替 roundf
#else
        aq[i] = (int16_t)roundf(v);
#endif
    }
}
