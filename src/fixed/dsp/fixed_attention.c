#include "fixed_attention.h"
#include <string.h>
#ifdef __HVX__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

enum { HEAD = DECODER_BLOCK_HEAD, GROUP = DECODER_BLOCK_HIDDEN / DECODER_BLOCK_KV };

#ifdef __HVX__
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
    for (size_t j = 0; j < a->len; j += 2) {
        int64_t product[2] = {0, 0};
        const size_t count = a->len - j < 2 ? 1 : 2;
#ifdef __HVX__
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
            s->qk[j + r] = fixed_product_code(product[r] + a->k.offset * q_total,
                                              sums[j + r] + (int64_t)HEAD * a->k.offset, a->q_in.offset, multiplier,
                                              a->qk);
    }
}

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
    for (size_t j = 0; j < a->len; ++j)
        for (size_t i = 0; i < HEAD; ++i) {
            product[i] += (uint32_t)v[j * HEAD + i] * p[j];
            column[i] += v[j * HEAD + i];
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
    fixed_mul(s->qk, a->qk, &a->scale, 1, a->len, a->scaled, s->scaled);
    struct fixed_encoding in = a->scaled;
    const uint16_t *scores = s->scaled;
    if (!a->first) {
        fixed_add(s->scaled, in, &a->mask_code, a->mask, 1, a->len, a->masked, s->masked);
        in = a->masked;
        scores = s->masked;
    }
#ifdef DECODER_BLOCK_PROFILE
    mark = attention_lap(s, FIXED_SEG_SCALE_MASK_WORK, mark);
#endif
    fixed_softmax(scores, a->len, in, a->probabilities, s->real, s->probabilities);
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
