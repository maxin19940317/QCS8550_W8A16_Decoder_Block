#include "fixed_attention.h"
#include "linear_hvx.h"
#include <string.h>
#ifdef __HVX__
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

enum { HEAD = DECODER_BLOCK_HEAD, GROUP = DECODER_BLOCK_HIDDEN / DECODER_BLOCK_KV };

#if defined(__HVX__) && !defined(DECODER_BLOCK_FIXED_QK_REDUCE4)
static inline int32_t sum_words(HVX_Vector v) {
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 4));
    return Q6_R_vextract_VR(v, 0);
}
#endif

// Scores of every row: sum((k + k_offset) * u) over unsigned q codes u, then scaled to qk codes.
static void score(const struct fixed_attention *a, const uint8_t *k, const int32_t *sums, const uint16_t *q,
                  struct fixed_attention_scratch *s) {
    int64_t q_total = 0;
    for (size_t i = 0; i < HEAD; ++i) q_total += q[i];
    const double multiplier = a->k.scale * a->q_in.scale / a->qk.scale;
#ifdef __HVX__
    // sum(k * u) = sum(k * (u - 32768)) + 32768 * sum(k). A pair of products stays below 2^25.
    for (size_t i = 0; i < HEAD; ++i) s->q[i] = (int16_t)((int32_t)q[i] - 32768);
    const HVX_Vector query = *(const HVX_Vector *)s->q;
#endif
#ifdef DECODER_BLOCK_FIXED_QK_UNROLL4
    for (size_t j = 0; j < a->len; j += 4) {
        int64_t product[4] = {0, 0, 0, 0};
        const size_t count = a->len - j < 4 ? a->len - j : 4;
#ifdef __HVX__
#ifdef DECODER_BLOCK_FIXED_QK_PREFETCH
        if ((j & 7u) == 0 && a->len - j >= 16)
            Q6_l2fetch_AP((void *)(k + (j + 8) * HEAD), HEXAGON_V64_CREATE_H(0, HEAD, HEAD, 8));
#endif
#ifdef DECODER_BLOCK_FIXED_QK_REDUCE4
        const HVX_VectorPair rows0 = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)(k + j * HEAD));
        const HVX_VectorPair rows1 = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)(k + (j + 2) * HEAD));
        const HVX_Vector reduced = decoder_hvx_reduce4_words(
            Q6_Vw_vdmpy_VhVh_sat(Q6_V_lo_W(rows0), query),
            Q6_Vw_vdmpy_VhVh_sat(Q6_V_hi_W(rows0), query),
            Q6_Vw_vdmpy_VhVh_sat(Q6_V_lo_W(rows1), query),
            Q6_Vw_vdmpy_VhVh_sat(Q6_V_hi_W(rows1), query));
        product[0] = Q6_R_vextract_VR(reduced, 0);
        product[1] = Q6_R_vextract_VR(reduced, 4);
        product[2] = Q6_R_vextract_VR(reduced, 8);
        product[3] = Q6_R_vextract_VR(reduced, 12);
        for (size_t r = 0; r < count; ++r) product[r] += (int64_t)32768 * sums[j + r];
#else
        for (size_t r = 0; r < count; r += 2) {
            const HVX_VectorPair rows = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)(k + (j + r) * HEAD));
            product[r] = sum_words(Q6_Vw_vdmpy_VhVh_sat(Q6_V_lo_W(rows), query));
            product[r + 1] = sum_words(Q6_Vw_vdmpy_VhVh_sat(Q6_V_hi_W(rows), query));
            product[r] += (int64_t)32768 * sums[j + r];
            if (r + 1 < count) product[r + 1] += (int64_t)32768 * sums[j + r + 1];
        }
#endif
#else
        for (size_t r = 0; r < count; ++r)
            for (size_t i = 0; i < HEAD; ++i) product[r] += (int32_t)k[(j + r) * HEAD + i] * (int64_t)q[i];
#endif
        for (size_t r = 0; r < count; ++r)
#ifdef DECODER_BLOCK_FIXED_QK_FAST_CODE
            s->qk[j + r] = fixed_product_code_fast(product[r] + a->k.offset * q_total,
                                                  sums[j + r] + (int64_t)HEAD * a->k.offset,
                                                  a->q_in.offset, multiplier, a->qk);
#else
            s->qk[j + r] = fixed_product_code(product[r] + a->k.offset * q_total,
                                              sums[j + r] + (int64_t)HEAD * a->k.offset, a->q_in.offset, multiplier,
                                              a->qk);
#endif
    }
#else
    for (size_t j = 0; j < a->len; j += 2) {
        int64_t product[2] = {0, 0};
        const size_t count = a->len - j < 2 ? 1 : 2;
#ifdef __HVX__
#ifdef DECODER_BLOCK_FIXED_QK_PREFETCH
        if ((j & 7u) == 0 && a->len - j >= 16)
            Q6_l2fetch_AP((void *)(k + (j + 8) * HEAD), HEXAGON_V64_CREATE_H(0, HEAD, HEAD, 8));
#endif
        // Two rows fill one vector; the capacity is even, so the pair is always inside the buffer.
        const HVX_VectorPair rows = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)(k + j * HEAD));
        product[0] = sum_words(Q6_Vw_vdmpy_VhVh_sat(Q6_V_lo_W(rows), query));
        product[1] = sum_words(Q6_Vw_vdmpy_VhVh_sat(Q6_V_hi_W(rows), query));
        for (size_t r = 0; r < count; ++r) product[r] += (int64_t)32768 * sums[j + r];
#else
        for (size_t r = 0; r < count; ++r)
            for (size_t i = 0; i < HEAD; ++i) product[r] += (int32_t)k[(j + r) * HEAD + i] * (int64_t)q[i];
#endif
        for (size_t r = 0; r < count; ++r)
#ifdef DECODER_BLOCK_FIXED_QK_FAST_CODE
            s->qk[j + r] = fixed_product_code_fast(product[r] + a->k.offset * q_total,
                                                  sums[j + r] + (int64_t)HEAD * a->k.offset,
                                                  a->q_in.offset, multiplier, a->qk);
#else
            s->qk[j + r] = fixed_product_code(product[r] + a->k.offset * q_total,
                                              sums[j + r] + (int64_t)HEAD * a->k.offset, a->q_in.offset, multiplier,
                                              a->qk);
#endif
    }
#endif
}

#ifdef DECODER_BLOCK_FIXED_QK_HEADPAIR
static void score_pair(const struct fixed_attention *a, const uint8_t *k, const int32_t *sums,
                       const uint16_t *q0, const uint16_t *q1, struct fixed_attention_scratch *s) {
    int64_t q_total0 = 0, q_total1 = 0;
    for (size_t i = 0; i < HEAD; ++i) {
        q_total0 += q0[i];
        q_total1 += q1[i];
        s->q[i] = (int16_t)((int32_t)q0[i] - 32768);
        s->q[HEAD + i] = (int16_t)((int32_t)q1[i] - 32768);
    }
    const double multiplier = a->k.scale * a->q_in.scale / a->qk.scale;
#ifdef __HVX__
    const HVX_Vector query0 = *(const HVX_Vector *)s->q;
    const HVX_Vector query1 = *(const HVX_Vector *)(s->q + HEAD);
#endif
    for (size_t j = 0; j < a->len; j += 4) {
        int64_t product0[4] = {0, 0, 0, 0}, product1[4] = {0, 0, 0, 0};
        const size_t count = a->len - j < 4 ? a->len - j : 4;
#ifdef __HVX__
#ifdef DECODER_BLOCK_FIXED_QK_PREFETCH
        if ((j & 7u) == 0 && a->len - j >= 16)
            Q6_l2fetch_AP((void *)(k + (j + 8) * HEAD), HEXAGON_V64_CREATE_H(0, HEAD, HEAD, 8));
#endif
        const HVX_VectorPair rows0 = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)(k + j * HEAD));
        const HVX_VectorPair rows1 = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)(k + (j + 2) * HEAD));
        const HVX_Vector reduced0 = decoder_hvx_reduce4_words(
            Q6_Vw_vdmpy_VhVh_sat(Q6_V_lo_W(rows0), query0),
            Q6_Vw_vdmpy_VhVh_sat(Q6_V_hi_W(rows0), query0),
            Q6_Vw_vdmpy_VhVh_sat(Q6_V_lo_W(rows1), query0),
            Q6_Vw_vdmpy_VhVh_sat(Q6_V_hi_W(rows1), query0));
        const HVX_Vector reduced1 = decoder_hvx_reduce4_words(
            Q6_Vw_vdmpy_VhVh_sat(Q6_V_lo_W(rows0), query1),
            Q6_Vw_vdmpy_VhVh_sat(Q6_V_hi_W(rows0), query1),
            Q6_Vw_vdmpy_VhVh_sat(Q6_V_lo_W(rows1), query1),
            Q6_Vw_vdmpy_VhVh_sat(Q6_V_hi_W(rows1), query1));
        product0[0] = Q6_R_vextract_VR(reduced0, 0);
        product0[1] = Q6_R_vextract_VR(reduced0, 4);
        product0[2] = Q6_R_vextract_VR(reduced0, 8);
        product0[3] = Q6_R_vextract_VR(reduced0, 12);
        product1[0] = Q6_R_vextract_VR(reduced1, 0);
        product1[1] = Q6_R_vextract_VR(reduced1, 4);
        product1[2] = Q6_R_vextract_VR(reduced1, 8);
        product1[3] = Q6_R_vextract_VR(reduced1, 12);
        for (size_t r = 0; r < count; ++r) {
            product0[r] += (int64_t)32768 * sums[j + r];
            product1[r] += (int64_t)32768 * sums[j + r];
        }
#else
        for (size_t r = 0; r < count; ++r)
            for (size_t i = 0; i < HEAD; ++i) {
                product0[r] += (int32_t)k[(j + r) * HEAD + i] * (int64_t)q0[i];
                product1[r] += (int32_t)k[(j + r) * HEAD + i] * (int64_t)q1[i];
            }
#endif
        for (size_t r = 0; r < count; ++r) {
#ifdef DECODER_BLOCK_FIXED_QK_FAST_CODE
            s->qk[j + r] = fixed_product_code_fast(product0[r] + a->k.offset * q_total0,
                                                  sums[j + r] + (int64_t)HEAD * a->k.offset,
                                                  a->q_in.offset, multiplier, a->qk);
            s->qk_pair[j + r] = fixed_product_code_fast(product1[r] + a->k.offset * q_total1,
                                                       sums[j + r] + (int64_t)HEAD * a->k.offset,
                                                       a->q_in.offset, multiplier, a->qk);
#else
            s->qk[j + r] = fixed_product_code(product0[r] + a->k.offset * q_total0,
                                              sums[j + r] + (int64_t)HEAD * a->k.offset,
                                              a->q_in.offset, multiplier, a->qk);
            s->qk_pair[j + r] = fixed_product_code(product1[r] + a->k.offset * q_total1,
                                                   sums[j + r] + (int64_t)HEAD * a->k.offset,
                                                   a->q_in.offset, multiplier, a->qk);
#endif
        }
    }
}
#endif

// Output of one head: sum over rows of (v + v_offset) * p over unsigned probability codes p.
static void gather(const struct fixed_attention *a, const uint8_t *v, const uint16_t *p, uint16_t *out) {
    int64_t p_total = 0;
    for (size_t j = 0; j < a->len; ++j) p_total += p[j];
    // The probabilities sum to about one, so sum(v * p) and sum(v) stay far inside 32 bits.
    uint32_t product[HEAD] __attribute__((aligned(128))), column[HEAD] __attribute__((aligned(128)));
#ifdef __HVX__
    HVX_VectorPair total = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero()), plain = total;
    for (size_t j = 0; j < a->len; j += 2) {
        const HVX_VectorPair rows = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)(v + j * HEAD));
        const HVX_Vector one = Q6_V_lo_W(rows), two = Q6_V_hi_W(rows);
        total = Q6_Wuw_vmpyacc_WuwVuhRuh(total, one, (uint32_t)p[j] * 0x00010001u);
        plain = Q6_Wuw_vmpyacc_WuwVuhRuh(plain, one, 0x00010001u);
        if (j + 1 < a->len) {
            total = Q6_Wuw_vmpyacc_WuwVuhRuh(total, two, (uint32_t)p[j + 1] * 0x00010001u);
            plain = Q6_Wuw_vmpyacc_WuwVuhRuh(plain, two, 0x00010001u);
        }
    }
    // The pair holds the even lanes first and the odd lanes second.
    HVX_VectorPair ordered = Q6_W_vshuff_VVR(Q6_V_hi_W(total), Q6_V_lo_W(total), -4);
    *(HVX_Vector *)product = Q6_V_lo_W(ordered);
    *(HVX_Vector *)(product + 32) = Q6_V_hi_W(ordered);
    ordered = Q6_W_vshuff_VVR(Q6_V_hi_W(plain), Q6_V_lo_W(plain), -4);
    *(HVX_Vector *)column = Q6_V_lo_W(ordered);
    *(HVX_Vector *)(column + 32) = Q6_V_hi_W(ordered);
#else
    for (size_t i = 0; i < HEAD; ++i) product[i] = column[i] = 0;
    for (size_t j = 0; j < a->len; ++j) {
        for (size_t i = 0; i < HEAD; ++i) {
            product[i] += (uint32_t)v[j * HEAD + i] * p[j];
            column[i] += v[j * HEAD + i];
        }
    }
#endif
    const double multiplier = a->v.scale * a->probabilities.scale / a->av.scale;
    for (size_t i = 0; i < HEAD; ++i)
        out[i] = fixed_product_code((int64_t)product[i] + a->v.offset * p_total,
                                    (int64_t)column[i] + (int64_t)a->len * a->v.offset, a->probabilities.offset,
                                    multiplier, a->av);
}

#ifdef DECODER_BLOCK_PROFILE
static inline uint64_t attention_lap(struct fixed_attention_scratch *s, int segment, uint64_t mark) {
    const uint64_t now = fixed_ticks_now();
    s->ticks[segment - FIXED_SEG_QK_WORK] += now - mark;
    return now;
}
#endif

static void attend_after_score(const struct fixed_attention *a, size_t head, struct fixed_attention_scratch *s) {
    const size_t group = head / GROUP;
#ifdef DECODER_BLOCK_PROFILE
    uint64_t mark = fixed_ticks_now();
#endif
#if !defined(DECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT) || !defined(DECODER_BLOCK_FIXED_SOFTMAX_LUT)
    struct fixed_encoding in = a->scaled;
#endif
    const uint16_t *scores;
#ifdef DECODER_BLOCK_FIXED_ATTN_SCALE_MASK_LUT
    if (a->first) {
        for (size_t i = 0; i < a->len; ++i) s->scaled[i] = a->scale_mask_table[s->qk[i]];
        scores = s->scaled;
    } else {
        for (size_t i = 0; i < a->len; ++i) s->masked[i] = a->scale_mask_table[s->qk[i]];
        scores = s->masked;
#ifndef DECODER_BLOCK_FIXED_SOFTMAX_LUT
        in = a->masked;
#endif
    }
#else
    fixed_mul(s->qk, a->qk, &a->scale, 1, a->len, a->scaled, s->scaled);
    scores = s->scaled;
    if (!a->first) {
        fixed_add(s->scaled, in, &a->mask_code, a->mask, 1, a->len, a->masked, s->masked);
#ifndef DECODER_BLOCK_FIXED_SOFTMAX_LUT
        in = a->masked;
#endif
        scores = s->masked;
    }
#endif
#ifdef DECODER_BLOCK_PROFILE
    mark = attention_lap(s, FIXED_SEG_SCALE_MASK_WORK, mark);
#endif
#ifdef DECODER_BLOCK_FIXED_SOFTMAX_LUT
    fixed_softmax_lut(scores, a->len, a->probabilities, a->softmax_exp_table, s->real, s->probabilities);
#else
    fixed_softmax(scores, a->len, in, a->probabilities, s->real, s->probabilities);
#endif
    if (a->dump_probabilities)
        memcpy(a->dump_probabilities + head * a->len, s->probabilities, a->len * sizeof(*s->probabilities));
#ifdef DECODER_BLOCK_PROFILE
    mark = attention_lap(s, FIXED_SEG_SOFTMAX_WORK, mark);
#endif
    gather(a, a->v8 + group * a->capacity * HEAD, s->probabilities, a->out + head * HEAD);
#ifdef DECODER_BLOCK_PROFILE
    attention_lap(s, FIXED_SEG_AV_WORK, mark);
#endif
}

void fixed_attend(const struct fixed_attention *a, size_t head, struct fixed_attention_scratch *s) {
    const size_t group = head / GROUP;
#ifdef DECODER_BLOCK_PROFILE
    uint64_t mark = fixed_ticks_now();
#endif
    score(a, a->k8 + group * a->capacity * HEAD, a->k_sums + group * a->capacity, a->q + head * HEAD, s);
    if (a->dump_qk) memcpy(a->dump_qk + head * a->len, s->qk, a->len * sizeof(*s->qk));
#ifdef DECODER_BLOCK_PROFILE
    mark = attention_lap(s, FIXED_SEG_QK_WORK, mark);
#endif
    attend_after_score(a, head, s);
}

#ifdef DECODER_BLOCK_FIXED_QK_HEADPAIR
void fixed_attend_pair(const struct fixed_attention *a, size_t first_head, size_t second_head,
                       struct fixed_attention_scratch *s) {
    const size_t group = first_head / GROUP;
#ifdef DECODER_BLOCK_PROFILE
    uint64_t mark = fixed_ticks_now();
#endif
    score_pair(a, a->k8 + group * a->capacity * HEAD, a->k_sums + group * a->capacity,
               a->q + first_head * HEAD, a->q + second_head * HEAD, s);
    if (a->dump_qk) {
        memcpy(a->dump_qk + first_head * a->len, s->qk, a->len * sizeof(*s->qk));
        memcpy(a->dump_qk + second_head * a->len, s->qk_pair, a->len * sizeof(*s->qk_pair));
    }
#ifdef DECODER_BLOCK_PROFILE
    mark = attention_lap(s, FIXED_SEG_QK_WORK, mark);
#endif
    attend_after_score(a, first_head, s);
    memcpy(s->qk, s->qk_pair, a->len * sizeof(*s->qk));
    attend_after_score(a, second_head, s);
}
#endif
