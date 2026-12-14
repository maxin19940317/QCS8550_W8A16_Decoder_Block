// P-TAIL：每输出元素的缩放尾部（A16_ACT_V2 §4）：t1 = (FP32)S（RNE，一次转换）、p1 = d·a_scale、y = t1·p1，两次独立 FP32 乘，禁止 FMA。
// 输入为精确 INT64 S。顺序固定：p1 先算。构建须 -ffp-contract=off。
//
// 精确 HVX 变体：读 INT32 和面（调用方保证每个值都在 INT32 内），t1 用 vconv_sf_w（模拟器实测为 RNE），
// 两次乘用 exact_fp32.h 的整数域精确乘，因此与上面的标量路径逐位一致；有限值检查同时向量化。
// S、d、y 须 128 字节对齐，n_out 须为 32 的倍数。返回 1 表示存在非有限输出。
#include "exact_fp32.h"
#include "kernels.h"
#include <string.h>

static inline uint32_t f2bits(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

void decoder_scale_output(const int64_t *S, const float *d, float a_scale, int n_out, float *y) {
    for (int n = 0; n < n_out; n++) {
        float p1 = d[n] * a_scale;
        float t1 = (float)S[n];
#if defined(TAIL_MUT) && TAIL_MUT == 1
        y[n] = t1;   // 负向核对变异：去掉最后一次乘法
        (void)p1;
#else
        y[n] = t1 * p1;
#endif
    }
}

int decoder_scale_output_hvx(const int32_t *S, const float *d, float a_scale, int n_out, float *y) {
    const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1);
    const HVX_Vector expmask = Q6_V_vsplat_R(0xFF), s23 = Q6_V_vsplat_R(23);
    const HVX_Vector va = Q6_V_vsplat_R((int)f2bits(a_scale));
    HVX_Vector bad = zero;
    for (int n = 0; n < n_out; n += 32) {
        const HVX_Vector t1 = Q6_Vsf_equals_Vw(*(const HVX_Vector *)(S + n));
        const HVX_Vector dv = *(const HVX_Vector *)(d + n);
        const HVX_Vector p1 = decoder_exact_mul_sf(dv, va);
        const HVX_Vector yv = decoder_exact_mul_sf(t1, p1);
        *(HVX_Vector *)(y + n) = yv;
        const HVX_Vector e = Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(yv, s23), expmask);
        bad = Q6_V_vor_VV(bad, Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(e, expmask), one, zero));
    }
    int32_t probe[32] __attribute__((aligned(128)));
    *(HVX_Vector *)probe = bad;
    int any = 0;
    for (int i = 0; i < 32; i++) any |= probe[i];
    return any;
}

int decoder_residual_add_hvx(float *y, const float *r, int n) {
    if (n <= 0 || n % 32 || ((uintptr_t)y & 127) || ((uintptr_t)r & 127)) return -1;
    const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1);
    const HVX_Vector expfull = Q6_V_vsplat_R(0x7F800000);
    int32_t probe[32] __attribute__((aligned(128)));
    HVX_Vector bad = zero;
    for (int i = 0; i < n; i += 32) {
        const HVX_Vector a = *(const HVX_Vector *)(y + i), b = *(const HVX_Vector *)(r + i);
        const HVX_Vector ea = Q6_V_vand_VV(a, expfull), eb = Q6_V_vand_VV(b, expfull);
        bad = Q6_V_vor_VV(bad, Q6_V_vor_VV(
            Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ea, expfull), one, zero),
            Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(eb, expfull), one, zero)));
    }
    *(HVX_Vector *)probe = bad;
    int any = 0;
    for (int i = 0; i < 32; i++) any |= probe[i];
    if (any) return -1;  // a non-finite input leaves the row untouched for the scalar loop
    HVX_Vector nonfinite = zero;
    for (int i = 0; i < n; i += 32) {
        const HVX_Vector a = *(const HVX_Vector *)(y + i), b = *(const HVX_Vector *)(r + i);
        const HVX_Vector s = decoder_exact_add_sf(a, b);
        *(HVX_Vector *)(y + i) = s;
        const HVX_Vector e = Q6_V_vand_VV(s, expfull);
        nonfinite = Q6_V_vor_VV(nonfinite, Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(e, expfull), one, zero));
    }
    *(HVX_Vector *)probe = nonfinite;
    any = 0;
    for (int i = 0; i < 32; i++) any |= probe[i];
    return any;
}
