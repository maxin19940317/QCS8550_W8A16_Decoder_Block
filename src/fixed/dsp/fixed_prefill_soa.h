#ifndef FIXED_PREFILL_SOA_H
#define FIXED_PREFILL_SOA_H

#include "fixed_prefill_kernels.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef __HVX__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#endif

struct project_soa {
    int32_t *memory, *correction, *m0, *m1, *m2, *valid;
    size_t outputs;
    const struct fixed_prefill_project_channel *channels;
};

static inline int project_soa_prepare(const struct fixed_prefill_project_channel *channels,
                               size_t outputs, int32_t *memory, size_t count,
                               struct project_soa *soa) {
    if (!channels || !soa || !memory || ((uintptr_t)memory & 127) || !outputs ||
        outputs % 32 || outputs > SIZE_MAX / 5 || count < outputs * 5)
        return -1;
    soa->memory = memory;
    soa->correction = soa->memory;
    soa->m0 = soa->correction + outputs;
    soa->m1 = soa->m0 + outputs;
    soa->m2 = soa->m1 + outputs;
    soa->valid = soa->m2 + outputs;
    soa->outputs = outputs;
    soa->channels = channels;
    for (size_t i = 0; i < outputs; ++i) {
        const int64_t correction = channels[i].blocks;
        const uint64_t multiplier = channels[i].integer_multiplier;
        const int valid = correction >= INT32_MIN && correction <= INT32_MAX &&
                          multiplier && multiplier <= (UINT64_C(1) << 40);
        soa->correction[i] = valid ? (int32_t)correction : 0;
        soa->m0[i] = (int32_t)(multiplier & 65535);
        soa->m1[i] = (int32_t)((multiplier >> 16) & 65535);
        soa->m2[i] = (int32_t)((multiplier >> 32) & 65535);
        soa->valid[i] = valid;
    }
    return 0;
}

static inline int project_soa_blocks(const int32_t *partial, size_t rows, size_t outputs,
                              struct fixed_encoding out,
                              const struct fixed_prefill_project_channel *channel,
                              const struct project_soa *soa, uint16_t *stage,
                              size_t stage_count, uint16_t *codes) {
    if (!soa || !soa->memory || channel != soa->channels || outputs != soa->outputs)
        return -1;
#ifndef __HVX__
    return fixed_prefill_project_blocks_prepared(partial, rows, outputs, out, channel,
                                                  stage, stage_count, codes);
#else
    if (((uintptr_t)partial & 127) != 0)
        return fixed_prefill_project_blocks_prepared(partial, rows, outputs, out, channel,
                                                      stage, stage_count, codes);
    if (!partial || !channel || !stage || !codes ||
        !rows || !outputs || outputs % 32 || rows > SIZE_MAX / outputs ||
        rows * outputs > SIZE_MAX / sizeof(*stage) || stage_count < rows * outputs ||
        stage == codes || out.offset > 0 || out.offset < -65535 ||
        !isfinite(out.scale) || !(out.scale > 0.0) ||
        !isfinite(out.scale * (double)(-out.offset > 65535 + out.offset
                                      ? -out.offset : 65535 + out.offset)))
        return -1;
    const size_t bytes = rows * outputs * sizeof(*stage);
    const uintptr_t a = (uintptr_t)stage, b = (uintptr_t)codes;
    if ((a < b ? b - a : a - b) < bytes) return -1;

    const HVX_Vector zero = Q6_V_vsplat_R(0);
    const HVX_Vector limit = Q6_V_vsplat_R(1 << 22), neg_limit = Q6_V_vsplat_R(-(1 << 22));
    const HVX_Vector bias = Q6_V_vsplat_R((int)UINT32_C(0x80800000));
    const HVX_Vector offset = Q6_V_vsplat_R(-out.offset);
    const HVX_Vector max_code = Q6_V_vsplat_R(65535), margin = Q6_V_vsplat_R(4096);
    uint16_t scratch[32];
    for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < outputs; col += 32) {
            const size_t at = row * outputs + col;
            const HVX_Vector p = *(const HVX_Vector *)(partial + at);
            const HVX_Vector correction = *(const HVX_Vector *)(soa->correction + col);
            const HVX_Vector block = Q6_Vw_vadd_VwVw(p, correction);
            HVX_VectorPred good = Q6_Q_vcmp_eq_VwVw(block, Q6_Vw_vadd_VwVw_sat(p, correction));
            good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VwVw(block, neg_limit));
            good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VwVw(limit, block));
            good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VwVw(*(const HVX_Vector *)(soa->valid + col), zero));
            const HVX_VectorPair p0 = Q6_W_vmpye_VwVuh(block, *(const HVX_Vector *)(soa->m0 + col));
            const HVX_VectorPair p1 = Q6_W_vmpye_VwVuh(block, *(const HVX_Vector *)(soa->m1 + col));
            /* vmpye's wide result is shifted left by 16 bits. */
            const HVX_Vector lo0 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p0), 16),
                                               Q6_Vw_vasl_VwR(Q6_V_hi_W(p0), 16));
            const HVX_Vector lo1 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p1), 16),
                                               Q6_Vw_vasl_VwR(Q6_V_hi_W(p1), 16));
            HVX_Vector low = Q6_Vw_vadd_VwVw(lo0, Q6_Vw_vasl_VwR(lo1, 16));
            HVX_Vector high = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_V_hi_W(p0), 16),
                                               Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_V_hi_W(p1), 16), 16));
            high = Q6_Vw_vadd_VwVw(high, Q6_Vuw_vlsr_VuwR(lo1, 16));
            high = Q6_Vw_vadd_VwVw(high, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(lo0, low), 1));
            high = Q6_Vw_vadd_VwVw(high, Q6_Vw_vmpyie_VwVuh(block, *(const HVX_Vector *)(soa->m2 + col)));
            const HVX_Vector unbiased = low;
            low = Q6_Vw_vadd_VwVw(low, bias);
            high = Q6_Vw_vadd_VwVw(high, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(unbiased, low), 1));
            const HVX_Vector error = Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(block), margin);
            good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(low, error));
            good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vsub_VwVw(zero, low), error));
            HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(good), -1);
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
            if (Q6_R_vextract_VR(bad, 0)) {
#ifdef FIXED_PREFILL_PROJECT_STATS
                int32_t bad_lanes[32] __attribute__((aligned(128)));
                *(HVX_Vector *)bad_lanes = Q6_V_vand_QR(Q6_Q_not_Q(good), 1);
                uint64_t invalid = 0;
                for (size_t lane = 0; lane < 32; ++lane) invalid += (uint64_t)(bad_lanes[lane] != 0);
                fixed_prefill_project_stats_record_vector(0, invalid);
#endif
                if (fixed_prefill_project_blocks_prepared(partial + at, 1, 32, out, channel + col,
                                                          scratch, 32, stage + at)) return -1;
            } else {
                const HVX_Vector result = Q6_Vw_vmin_VwVw(max_code,
                    Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(high, offset)));
                const HVX_Vector packed = Q6_Vuh_vpack_VwVw_sat(result, result);
                memcpy(stage + at, &packed, 32 * sizeof(*stage));
#ifdef FIXED_PREFILL_PROJECT_STATS
                fixed_prefill_project_stats_record_vector(1, 0);
#endif
            }
        }
    }
    memcpy(codes, stage, bytes);
    return 0;
#endif
}

#ifdef DECODER_BLOCK_FIXED_T512_PROJ_NO_STAGE
/* Internal non-transactional direct-output entry for private prefill buffers. */
static inline int project_soa_blocks_direct_range(const int32_t *partial, size_t rows, size_t outputs,
                                                  size_t col_begin, size_t col_end,
                                                  struct fixed_encoding out,
                                                  const struct fixed_prefill_project_channel *channel,
                                                  const struct project_soa *soa, uint16_t *codes) {
    if (!soa || !soa->memory || channel != soa->channels || outputs != soa->outputs ||
        !partial || !channel || !codes || !rows || !outputs || outputs % 32 ||
        col_begin > col_end || col_end > outputs || (col_begin % 32) || (col_end % 32) ||
        rows > SIZE_MAX / outputs || rows * outputs > SIZE_MAX / sizeof(*codes) ||
        out.offset > 0 || out.offset < -65535 ||
        !isfinite(out.scale) || !(out.scale > 0.0) ||
        !isfinite(out.scale * (double)(-out.offset > 65535 + out.offset
                                      ? -out.offset : 65535 + out.offset)))
        return -1;
#ifndef __HVX__
    uint16_t scratch[32];
    for (size_t row = 0; row < rows; ++row)
        for (size_t col = col_begin; col < col_end; col += 32) {
            const size_t at = row * outputs + col;
            if (fixed_prefill_project_blocks_prepared(partial + at, 1, 32, out, channel + col,
                                                      scratch, 32, codes + at)) return -1;
        }
    return 0;
#else
    if (((uintptr_t)partial & 127) != 0) {
        uint16_t scratch[32];
        for (size_t row = 0; row < rows; ++row)
            for (size_t col = col_begin; col < col_end; col += 32) {
                const size_t at = row * outputs + col;
                if (fixed_prefill_project_blocks_prepared(partial + at, 1, 32, out, channel + col,
                                                          scratch, 32, codes + at)) return -1;
            }
        return 0;
    }
    const HVX_Vector zero = Q6_V_vsplat_R(0);
    const HVX_Vector limit = Q6_V_vsplat_R(1 << 22), neg_limit = Q6_V_vsplat_R(-(1 << 22));
    const HVX_Vector bias = Q6_V_vsplat_R((int)UINT32_C(0x80800000));
    const HVX_Vector offset = Q6_V_vsplat_R(-out.offset);
    const HVX_Vector max_code = Q6_V_vsplat_R(65535), margin = Q6_V_vsplat_R(4096);
    uint16_t scratch[32];
#if defined(DECODER_BLOCK_FIXED_T512_PROJ_BLOCKED_SOA) && !defined(FIXED_PREFILL_PROJECT_STATS)
    for (size_t row0 = 0; row0 < rows; row0 += 64) {
        const size_t rcount = rows - row0 < 64 ? rows - row0 : 64;
        for (size_t col = col_begin; col < col_end; col += 32) {
            const HVX_Vector correction = *(const HVX_Vector *)(soa->correction + col);
            const HVX_Vector vm0 = *(const HVX_Vector *)(soa->m0 + col);
            const HVX_Vector vm1 = *(const HVX_Vector *)(soa->m1 + col);
            const HVX_Vector vm2 = *(const HVX_Vector *)(soa->m2 + col);
            const HVX_VectorPred vvalid = Q6_Q_vcmp_gt_VwVw(*(const HVX_Vector *)(soa->valid + col), zero);
            uint64_t bad_mask = 0;
            for (size_t r = 0; r < rcount; ++r) {
                const size_t at = (row0 + r) * outputs + col;
                const HVX_Vector p = *(const HVX_Vector *)(partial + at);
                const HVX_Vector block = Q6_Vw_vadd_VwVw(p, correction);
                HVX_VectorPred good = Q6_Q_and_QQ(vvalid, Q6_Q_vcmp_eq_VwVw(block, Q6_Vw_vadd_VwVw_sat(p, correction)));
                good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VwVw(block, neg_limit));
                good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VwVw(limit, block));
                const HVX_VectorPair p0 = Q6_W_vmpye_VwVuh(block, vm0);
                const HVX_VectorPair p1 = Q6_W_vmpye_VwVuh(block, vm1);
                const HVX_Vector lo0 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p0), 16),
                                                   Q6_Vw_vasl_VwR(Q6_V_hi_W(p0), 16));
                const HVX_Vector lo1 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p1), 16),
                                                   Q6_Vw_vasl_VwR(Q6_V_hi_W(p1), 16));
                HVX_Vector low = Q6_Vw_vadd_VwVw(lo0, Q6_Vw_vasl_VwR(lo1, 16));
                HVX_Vector high = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_V_hi_W(p0), 16),
                                                   Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_V_hi_W(p1), 16), 16));
                high = Q6_Vw_vadd_VwVw(high, Q6_Vuw_vlsr_VuwR(lo1, 16));
                high = Q6_Vw_vadd_VwVw(high, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(lo0, low), 1));
                high = Q6_Vw_vadd_VwVw(high, Q6_Vw_vmpyie_VwVuh(block, vm2));
                const HVX_Vector unbiased = low;
                low = Q6_Vw_vadd_VwVw(low, bias);
                high = Q6_Vw_vadd_VwVw(high, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(unbiased, low), 1));
                const HVX_Vector error = Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(block), margin);
                good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(low, error));
                good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vsub_VwVw(zero, low), error));
                HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(good), -1);
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
                bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
                const HVX_Vector result = Q6_Vw_vmin_VwVw(max_code,
                    Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(high, offset)));
                const HVX_Vector packed = Q6_Vuh_vpack_VwVw_sat(result, result);
                memcpy(codes + at, &packed, 32 * sizeof(*codes));
                if (Q6_R_vextract_VR(bad, 0)) bad_mask |= UINT64_C(1) << r;
            }
            if (__builtin_expect(bad_mask != 0, 0)) {
                for (size_t r = 0; r < rcount; ++r) {
                    if (bad_mask & (UINT64_C(1) << r)) {
                        const size_t at = (row0 + r) * outputs + col;
                        if (fixed_prefill_project_blocks_prepared(partial + at, 1, 32, out, channel + col,
                                                                  scratch, 32, codes + at)) return -1;
                    }
                }
            }
        }
    }
    return 0;
#endif
    for (size_t col = col_begin; col < col_end; col += 32) {
        const HVX_Vector correction = *(const HVX_Vector *)(soa->correction + col);
        const HVX_Vector vm0 = *(const HVX_Vector *)(soa->m0 + col);
        const HVX_Vector vm1 = *(const HVX_Vector *)(soa->m1 + col);
        const HVX_Vector vm2 = *(const HVX_Vector *)(soa->m2 + col);
        const HVX_VectorPred vvalid = Q6_Q_vcmp_gt_VwVw(*(const HVX_Vector *)(soa->valid + col), zero);
        for (size_t row = 0; row < rows; ++row) {
            const size_t at = row * outputs + col;
            const HVX_Vector p = *(const HVX_Vector *)(partial + at);
            const HVX_Vector block = Q6_Vw_vadd_VwVw(p, correction);
            HVX_VectorPred good = Q6_Q_and_QQ(vvalid, Q6_Q_vcmp_eq_VwVw(block, Q6_Vw_vadd_VwVw_sat(p, correction)));
            good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VwVw(block, neg_limit));
            good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VwVw(limit, block));
            const HVX_VectorPair p0 = Q6_W_vmpye_VwVuh(block, vm0);
            const HVX_VectorPair p1 = Q6_W_vmpye_VwVuh(block, vm1);
            const HVX_Vector lo0 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p0), 16),
                                               Q6_Vw_vasl_VwR(Q6_V_hi_W(p0), 16));
            const HVX_Vector lo1 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(Q6_V_lo_W(p1), 16),
                                               Q6_Vw_vasl_VwR(Q6_V_hi_W(p1), 16));
            HVX_Vector low = Q6_Vw_vadd_VwVw(lo0, Q6_Vw_vasl_VwR(lo1, 16));
            HVX_Vector high = Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(Q6_V_hi_W(p0), 16),
                                               Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_V_hi_W(p1), 16), 16));
            high = Q6_Vw_vadd_VwVw(high, Q6_Vuw_vlsr_VuwR(lo1, 16));
            high = Q6_Vw_vadd_VwVw(high, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(lo0, low), 1));
            high = Q6_Vw_vadd_VwVw(high, Q6_Vw_vmpyie_VwVuh(block, vm2));
            const HVX_Vector unbiased = low;
            low = Q6_Vw_vadd_VwVw(low, bias);
            high = Q6_Vw_vadd_VwVw(high, Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(unbiased, low), 1));
            const HVX_Vector error = Q6_Vw_vadd_VwVw(Q6_Vw_vabs_Vw(block), margin);
            good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(low, error));
            good = Q6_Q_and_QQ(good, Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vsub_VwVw(zero, low), error));
            HVX_Vector bad = Q6_V_vand_QR(Q6_Q_not_Q(good), -1);
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 64));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 32));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 16));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 8));
            bad = Q6_V_vor_VV(bad, Q6_V_vror_VR(bad, 4));
            if (Q6_R_vextract_VR(bad, 0)) {
#ifdef FIXED_PREFILL_PROJECT_STATS
                int32_t bad_lanes[32] __attribute__((aligned(128)));
                *(HVX_Vector *)bad_lanes = Q6_V_vand_QR(Q6_Q_not_Q(good), 1);
                uint64_t invalid = 0;
                for (size_t lane = 0; lane < 32; ++lane) invalid += (uint64_t)(bad_lanes[lane] != 0);
                fixed_prefill_project_stats_record_vector(0, invalid);
#endif
                if (fixed_prefill_project_blocks_prepared(partial + at, 1, 32, out, channel + col,
                                                          scratch, 32, codes + at)) return -1;
            } else {
                const HVX_Vector result = Q6_Vw_vmin_VwVw(max_code,
                    Q6_Vw_vmax_VwVw(zero, Q6_Vw_vadd_VwVw(high, offset)));
                const HVX_Vector packed = Q6_Vuh_vpack_VwVw_sat(result, result);
                memcpy(codes + at, &packed, 32 * sizeof(*codes));
#ifdef FIXED_PREFILL_PROJECT_STATS
                fixed_prefill_project_stats_record_vector(1, 0);
#endif
            }
        }
    }
    return 0;
#endif
}

static inline int project_soa_blocks_direct(const int32_t *partial, size_t rows, size_t outputs,
                                            struct fixed_encoding out,
                                            const struct fixed_prefill_project_channel *channel,
                                            const struct project_soa *soa, uint16_t *codes) {
    return project_soa_blocks_direct_range(partial, rows, outputs, 0, outputs, out, channel, soa, codes);
}
#endif

#endif
