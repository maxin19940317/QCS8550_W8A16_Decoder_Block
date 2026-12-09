// P-AMAX：对一行 K 个 FP32 求绝对值最大值（跨 K 归约）。K 为 32 的倍数，x 128 字节对齐。
// 实现：清符号位后按整数位序取最大值（非负有限 FP32 的位序与数值序一致，结果精确，无舍入）；
// 末尾以位值 ≥ 0x7F800000 识别非有限输入（Inf/NaN），返回哨兵 0xFFFFFFFF（行级常数开销，进入截距）。
#include "kernels.h"

static int32_t g_tmp[32] __attribute__((aligned(128)));

uint32_t decoder_quant_amax(const float *x, int K) {
    const HVX_Vector absmask = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector *p = (const HVX_Vector *)x;
    HVX_Vector m = Q6_V_vzero();
#if defined(AMAX_MUT) && AMAX_MUT == 2
    for (int i = 0; i < K / 32; i++) m = Q6_Vw_vmax_VwVw(m, p[i]);   // 负向核对变异：不清符号位
    (void)absmask;
#else
    for (int i = 0; i < K / 32; i++) m = Q6_Vw_vmax_VwVw(m, Q6_V_vand_VV(p[i], absmask));
#endif
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 64));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 32));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 16));
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 8));
#if !(defined(AMAX_MUT) && AMAX_MUT == 1)   // 负向核对变异：AMAX_MUT=1 省最后一步归约
    m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, 4));
#endif
    *(HVX_Vector *)g_tmp = m;
    uint32_t r = (uint32_t)g_tmp[0];
    return r >= 0x7F800000u ? 0xFFFFFFFFu : r;
}
