// P3 点积：激活按 token 一次性拆成 lo(u8)/hi(s8)，权重用原始行主序 [N,K]，一趟算 4 个输出。
// 要求 K % 128 == 0；w、aq、lo、hi 均 128 字节对齐。
// 精确性（计算推导）：a = lo + 256·hi，两面各用独立 INT32 累加到全 K。合法域 |w| <= 127、K <= 8192 时，
//   32 个 lane 之和：|Σ w·lo| <= 8192·127·255 = 265,297,920，|Σ w·hi| <= 8192·127·128 = 133,169,152，均小于 2^31；
//   最后每输出元素一次 INT64 合并 S = ΣL + 256·ΣH。
#include <stddef.h>
#include <stdint.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "linear_hvx.h"

static inline int32_t hsum(HVX_Vector v) {
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 4));
    return Q6_R_vextract_VR(v, 0);
}

static inline int64_t merge(HVX_Vector l, HVX_Vector h) {
    return (int64_t)hsum(l) + 256 * (int64_t)hsum(h);
}

// 一次归约 4 个累加向量：两级 2×2 转置相加后，每 4 个 lane 依次为四个输出的部分和，再做三次循环移位相加；
// 返回向量的 lane 0..3 即四个总和。中间值都是各自 32 lane 的子集和，沿用文件头的 INT32 界。
static inline HVX_Vector reduce4(HVX_Vector a, HVX_Vector b, HVX_Vector c, HVX_Vector d) {
    HVX_VectorPair p = Q6_W_vshuff_VVR(b, a, 4);
    const HVX_Vector ab = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p), Q6_V_hi_W(p));
    p = Q6_W_vshuff_VVR(d, c, 4);
    const HVX_Vector cd = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p), Q6_V_hi_W(p));
    p = Q6_W_vshuff_VVR(cd, ab, 8);
    HVX_Vector r = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p), Q6_V_hi_W(p));
    r = Q6_Vw_vadd_VwVw(r, Q6_V_vror_VR(r, 64));
    r = Q6_Vw_vadd_VwVw(r, Q6_V_vror_VR(r, 32));
#if !(defined(RED_MUT) && RED_MUT == 1)   // 负向核对变异：省最后一步归约
    r = Q6_Vw_vadd_VwVw(r, Q6_V_vror_VR(r, 16));
#endif
    return r;
}

static inline void merge4(HVX_Vector l, HVX_Vector h, int64_t *S) {
    int32_t vl[32] __attribute__((aligned(128))), vh[32] __attribute__((aligned(128)));
    *(HVX_Vector *)vl = l;
    *(HVX_Vector *)vh = h;
    for (int i = 0; i < 4; i++)
        S[i] = (int64_t)vl[i] + 256 * (int64_t)vh[i];
}

// 预取 bytes 字节（128 的倍数，<= 255 行）到 L2
static inline void prefetch(const void *p, int bytes) {
    const uint32_t desc = (128u << 16) | (128u << 8) | (uint32_t)(bytes / 128);
    __asm__ volatile("l2fetch(%0,%1)" : : "r"(p), "r"(desc));
}

void decoder_linear_dot(const int8_t *w, const int16_t *aq, int K, int N, uint8_t *lo, int8_t *hi, int64_t *S, int pf, int vred, const int8_t *wend) {
    if (pf > 1 && w < wend)             // 预取距离模式：先铺满起始窗口
        decoder_linear_prefetch(w, (size_t)(wend - w) < (size_t)pf ? (size_t)(wend - w) : (size_t)pf);
    const int blocks = K / 128;
    const HVX_Vector mask = Q6_V_vsplat_R(0x00FF00FF);
    const HVX_Vector *a = (const HVX_Vector *)aq;
    HVX_Vector *vlo = (HVX_Vector *)lo, *vhi = (HVX_Vector *)hi;
    for (int b = 0; b < blocks; b++) {
        const HVX_Vector a0 = a[2 * b], a1 = a[2 * b + 1];
        vlo[b] = Q6_Vub_vpack_VhVh_sat(Q6_V_vand_VV(a1, mask), Q6_V_vand_VV(a0, mask));
        vhi[b] = Q6_Vb_vpack_VhVh_sat(Q6_Vh_vasr_VhR(a1, 8), Q6_Vh_vasr_VhR(a0, 8));
    }
#if defined(P3_MUT) && P3_MUT == 1
    const int used = blocks - 1;   // 负向核对变异：少算最后一个块
#else
    const int used = blocks;
#endif
    int n = 0;
    for (; n + 4 <= N; n += 4) {
        const HVX_Vector *w0 = (const HVX_Vector *)(w + (size_t)n * K);
        const HVX_Vector *w1 = w0 + blocks, *w2 = w1 + blocks, *w3 = w2 + blocks;
        if (pf > 1) {                    // 持续向前 pf 字节处预取本组大小的一段，不越过权重末尾
            const int8_t *t = (const int8_t *)w0 + pf;
            if (t < wend)
                decoder_linear_prefetch(t, (size_t)(wend - t) < (size_t)4 * K ? (size_t)(wend - t) : (size_t)4 * K);
        } else if (pf && n + 8 <= N && 4 * K / 128 <= 255)
            prefetch(w3 + blocks, 4 * K);
        HVX_Vector l0 = Q6_V_vzero(), l1 = l0, l2 = l0, l3 = l0, h0 = l0, h1 = l0, h2 = l0, h3 = l0;
        for (int b = 0; b < used; b++) {
            const HVX_Vector x = vlo[b], y = vhi[b];
            const HVX_Vector v0 = w0[b], v1 = w1[b], v2 = w2[b], v3 = w3[b];
            l0 = Q6_Vw_vrmpyacc_VwVubVb(l0, x, v0);
            h0 = Q6_Vw_vrmpyacc_VwVbVb(h0, v0, y);
            l1 = Q6_Vw_vrmpyacc_VwVubVb(l1, x, v1);
            h1 = Q6_Vw_vrmpyacc_VwVbVb(h1, v1, y);
            l2 = Q6_Vw_vrmpyacc_VwVubVb(l2, x, v2);
            h2 = Q6_Vw_vrmpyacc_VwVbVb(h2, v2, y);
            l3 = Q6_Vw_vrmpyacc_VwVubVb(l3, x, v3);
            h3 = Q6_Vw_vrmpyacc_VwVbVb(h3, v3, y);
        }
        if (vred) {
            merge4(reduce4(l0, l1, l2, l3), reduce4(h0, h1, h2, h3), S + n);
        } else {
            S[n] = merge(l0, h0);
            S[n + 1] = merge(l1, h1);
            S[n + 2] = merge(l2, h2);
            S[n + 3] = merge(l3, h3);
        }
    }
    for (; n < N; n++) {
        const HVX_Vector *w0 = (const HVX_Vector *)(w + (size_t)n * K);
        HVX_Vector l0 = Q6_V_vzero(), h0 = l0;
        for (int b = 0; b < used; b++) {
            l0 = Q6_Vw_vrmpyacc_VwVubVb(l0, vlo[b], w0[b]);
            h0 = Q6_Vw_vrmpyacc_VwVbVb(h0, w0[b], vhi[b]);
        }
        S[n] = merge(l0, h0);
    }
}

void decoder_linear_prefetch(const void *p, size_t bytes) {
    const uint8_t *c = p;
    while (bytes) {
        const size_t n = bytes < 255u * 128u ? bytes : 255u * 128u;
        prefetch(c, (int)n);
        c += n;
        bytes -= n;
    }
}
