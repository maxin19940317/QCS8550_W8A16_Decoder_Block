// P-TAIL：每输出元素的缩放尾部（A16_ACT_V2 §4）：t1 = (FP32)S（RNE，一次转换）、p1 = d·a_scale、y = t1·p1，两次独立 FP32 乘，禁止 FMA。
// 输入为精确 INT64 S。顺序固定：p1 先算。构建须 -ffp-contract=off。
#include "kernels.h"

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
