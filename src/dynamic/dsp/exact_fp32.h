// Exact IEEE-754 binary32 multiply in the integer domain, for HVX. No qf32 is involved: the 48-bit
// significand product is formed with vdmpy pairs (same-index pairing, verified on the simulator), rounded
// to 24 bits with RNE (guard / sticky / tie-to-even) and reassembled, so the result is bit-identical to a
// scalar IEEE multiply. Operands must be finite; a zero operand gives a zero product and a subnormal
// operand is normalised before the product. Gradual underflow is rounded directly from the exact product;
// a product that overflows returns infinity, which the callers' ranges do not reach.
//
// Negative-check variants (regression only): -DQNT_EXACT_MUT=1 drops the tie-to-even low bit,
// =2 shifts the exponent bias by one, =3 drops the rounding carry.
#ifndef QCS_DECODER_BLOCK_EXACT_FP32_H
#define QCS_DECODER_BLOCK_EXACT_FP32_H
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#if defined(QNT_EXACT_MUT) && QNT_EXACT_MUT == 2
#define EXACT_BIG_BIAS 125
#define EXACT_SMALL_BIAS 126
#else
#define EXACT_BIG_BIAS 126
#define EXACT_SMALL_BIAS 127
#endif

static inline HVX_Vector decoder_exact_mul_sf(HVX_Vector a, HVX_Vector b) {
    const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1);
    const HVX_Vector absmask = Q6_V_vsplat_R(0x7FFFFFFF), fracmask = Q6_V_vsplat_R(0x7FFFFF);
    const HVX_Vector expmask = Q6_V_vsplat_R(0xFF), implicit = Q6_V_vsplat_R(0x800000);
    const HVX_Vector low12 = Q6_V_vsplat_R(0xFFF), low24 = Q6_V_vsplat_R(0xFFFFFF);
    const HVX_Vector s23 = Q6_V_vsplat_R(23), s22 = Q6_V_vsplat_R(22), s12 = Q6_V_vsplat_R(12);
    const HVX_Vector s8 = Q6_V_vsplat_R(8);
    const HVX_Vector s16 = Q6_V_vsplat_R(16), s24 = Q6_V_vsplat_R(24);
    const HVX_Vector sticky_hi = Q6_V_vsplat_R(0x7FFFFF), sticky_lo = Q6_V_vsplat_R(0x3FFFFF);
    const HVX_Vector big_edge = Q6_V_vsplat_R(0x7FFFFF), signmask = Q6_V_vsplat_R((int)0x80000000u);
    const HVX_Vector sign = Q6_V_vand_VV(Q6_V_vxor_VV(a, b), signmask);
    const HVX_Vector abs_a = Q6_V_vand_VV(a, absmask), abs_b = Q6_V_vand_VV(b, absmask);
    const HVX_Vector ea = Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(abs_a, s23), expmask);
    const HVX_Vector eb = Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(abs_b, s23), expmask);
    // A subnormal operand keeps its fraction without the implicit bit and uses exponent 1.
    const HVX_Vector ma = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ea, zero), Q6_V_vand_VV(abs_a, fracmask),
                                        Q6_V_vor_VV(Q6_V_vand_VV(abs_a, fracmask), implicit));
    const HVX_Vector mb = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(eb, zero), Q6_V_vand_VV(abs_b, fracmask),
                                        Q6_V_vor_VV(Q6_V_vand_VV(abs_b, fracmask), implicit));
    const HVX_Vector na = Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_Vuw_vcl0_Vuw(ma), s8), zero);
    const HVX_Vector nb = Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_Vuw_vcl0_Vuw(mb), s8), zero);
    const HVX_Vector ma_norm = Q6_Vw_vasl_VwVw(ma, na), mb_norm = Q6_Vw_vasl_VwVw(mb, nb);
    const HVX_Vector ea1 = Q6_Vw_vsub_VwVw(Q6_Vw_vmax_VwVw(ea, one), na);
    const HVX_Vector eb1 = Q6_Vw_vsub_VwVw(Q6_Vw_vmax_VwVw(eb, one), nb);
    const HVX_Vector ahi = Q6_Vw_vlsr_VwVw(ma_norm, s12), alo = Q6_V_vand_VV(ma_norm, low12);
    const HVX_Vector bhi = Q6_Vw_vlsr_VwVw(mb_norm, s12), blo = Q6_V_vand_VV(mb_norm, low12);
    // 48-bit exact product P = A*2^24 + S*2^12 + C, with A, S and C inside 32 bits. vdmpy pairs
    // halfwords with the same index, so a single product keeps both operands in the low halfword and
    // the cross sum puts one operand's halves in the opposite order.
    const HVX_Vector pa = Q6_Vw_vdmpy_VhVh_sat(ahi, bhi);  // ahi*bhi + 0*0
    const HVX_Vector pc = Q6_Vw_vdmpy_VhVh_sat(alo, blo);  // alo*blo + 0*0
    const HVX_Vector ps = Q6_Vw_vdmpy_VhVh_sat(Q6_V_vor_VV(ahi, Q6_Vw_vasl_VwVw(alo, s16)),
                                               Q6_V_vor_VV(blo, Q6_Vw_vasl_VwVw(bhi, s16)));  // ahi*blo + alo*bhi
    const HVX_Vector lo_part = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vand_VV(ps, low12), s12), pc);
    const HVX_Vector p_hi = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(pa, Q6_Vw_vlsr_VwVw(ps, s12)),
                                            Q6_Vw_vlsr_VwVw(lo_part, s24));
    const HVX_Vector p_lo = Q6_V_vand_VV(lo_part, low24);
    const HVX_VectorPred big = Q6_Q_vcmp_gt_VwVw(p_hi, big_edge);  // P >= 2^47
    const HVX_Vector m24 = Q6_V_vmux_QVV(big, p_hi,
        Q6_V_vand_VV(Q6_V_vor_VV(Q6_Vw_vasl_VwVw(p_hi, one), Q6_Vw_vlsr_VwVw(p_lo, s23)), low24));
    const HVX_Vector guard = Q6_V_vmux_QVV(big, Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(p_lo, s23), one),
                                           Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(p_lo, s22), one));
    const HVX_Vector sticky = Q6_V_vmux_QVV(big,
        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(p_lo, sticky_hi), zero), one, zero),
        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(p_lo, sticky_lo), zero), one, zero));
#if defined(QNT_EXACT_MUT) && QNT_EXACT_MUT == 1
    const HVX_Vector round_up = Q6_V_vand_VV(guard, sticky);  // variant: no tie-to-even low bit
#else
    const HVX_Vector round_up = Q6_V_vand_VV(guard, Q6_V_vor_VV(sticky, Q6_V_vand_VV(m24, one)));
#endif
    HVX_Vector sig = Q6_Vw_vadd_VwVw(m24, round_up);
    const HVX_Vector raw_ef = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(ea1, eb1),
        Q6_V_vmux_QVV(big, Q6_V_vsplat_R(EXACT_BIG_BIAS), Q6_V_vsplat_R(EXACT_SMALL_BIAS)));
    HVX_Vector ef = raw_ef;
#if !(defined(QNT_EXACT_MUT) && QNT_EXACT_MUT == 3)
    const HVX_VectorPred carry = Q6_Q_vcmp_eq_VwVw(sig, Q6_V_vsplat_R(0x1000000));
    sig = Q6_V_vmux_QVV(carry, implicit, sig);  // variant 3 omits this carry
    ef = Q6_Vw_vadd_VwVw(ef, Q6_V_vmux_QVV(carry, one, zero));
#endif
    HVX_Vector bits = Q6_V_vor_VV(sign, Q6_V_vor_VV(Q6_Vw_vasl_VwVw(ef, s23), Q6_V_vand_VV(sig, fracmask)));
    // For ef < 1, round the unrounded normalised significand directly into the subnormal field. Keeping
    // the original tail as one sticky bit is sufficient because every extra discarded bit comes from m24.
    const HVX_Vector sub_shift = Q6_Vw_vmin_VwVw(
        Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(one, raw_ef), one), s24);
    const HVX_Vector sub_guard_shift = Q6_Vw_vsub_VwVw(sub_shift, one);
    HVX_Vector sub_sig = Q6_Vw_vlsr_VwVw(m24, sub_shift);
    const HVX_Vector sub_guard = Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(m24, sub_guard_shift), one);
    const HVX_Vector sub_mask = Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwVw(one, sub_guard_shift), one);
    const HVX_Vector sub_sticky = Q6_V_vor_VV(Q6_V_vor_VV(guard, sticky),
        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(m24, sub_mask), zero), one, zero));
    sub_sig = Q6_Vw_vadd_VwVw(sub_sig, Q6_V_vand_VV(sub_guard,
        Q6_V_vor_VV(sub_sticky, Q6_V_vand_VV(sub_sig, one))));
    const HVX_VectorPred underflow = Q6_Q_vcmp_gt_VwVw(one, raw_ef);
    const HVX_VectorPred rounds_subnormal = Q6_Q_vcmp_gt_VwVw(raw_ef, Q6_V_vsplat_R(-24));
    bits = Q6_V_vmux_QVV(underflow,
        Q6_V_vmux_QVV(rounds_subnormal, Q6_V_vor_VV(sign, sub_sig), sign), bits);
    const HVX_Vector zero_operand = Q6_V_vor_VV(
        Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(abs_a, zero), one, zero),
        Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(abs_b, zero), one, zero));
    bits = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(zero_operand, zero), sign, bits);
    bits = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(ef, Q6_V_vsplat_R(254)),
                         Q6_V_vor_VV(sign, Q6_V_vsplat_R(0x7F800000)), bits);  // overflow
    return bits;
}

// Exact IEEE-754 binary32 addition in the integer domain: one RNE rounding, bit-identical to a scalar
// IEEE add for finite operands. Both operands are aligned to the larger exponent with a sticky bit for
// the bits shifted out, the significands are added or subtracted, the result is normalised without
// dropping below exponent 1 (so subnormal results keep their exact rounding) and rounded at a fixed
// position. Signed zeros, exact cancellation (+0 in RNE), subnormal results and overflow to infinity
// are handled. NaN and infinity inputs are not supported; the caller checks for them.
static inline HVX_Vector decoder_exact_add_sf(HVX_Vector a, HVX_Vector b) {
    const HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1);
    const HVX_Vector absmask = Q6_V_vsplat_R(0x7FFFFFFF), fracmask = Q6_V_vsplat_R(0x7FFFFF);
    const HVX_Vector expmask = Q6_V_vsplat_R(0xFF), implicit = Q6_V_vsplat_R(0x800000);
    const HVX_Vector signmask = Q6_V_vsplat_R((int)0x80000000u), expfull = Q6_V_vsplat_R(0x7F800000);
    const HVX_Vector s23 = Q6_V_vsplat_R(23), s3 = Q6_V_vsplat_R(3), s2 = Q6_V_vsplat_R(2), s31 = Q6_V_vsplat_R(31);
    (void)s2;  // unused in the shifted-guard variant
    const HVX_Vector abs_a = Q6_V_vand_VV(a, absmask), abs_b = Q6_V_vand_VV(b, absmask);
    const HVX_Vector ea = Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(abs_a, s23), expmask);
    const HVX_Vector eb = Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(abs_b, s23), expmask);
    const HVX_Vector sa = Q6_V_vand_VV(a, signmask), sb = Q6_V_vand_VV(b, signmask);
    const HVX_Vector ma = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ea, zero), Q6_V_vand_VV(abs_a, fracmask),
                                        Q6_V_vor_VV(Q6_V_vand_VV(abs_a, fracmask), implicit));
    const HVX_Vector mb = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(eb, zero), Q6_V_vand_VV(abs_b, fracmask),
                                        Q6_V_vor_VV(Q6_V_vand_VV(abs_b, fracmask), implicit));
    const HVX_Vector Ea = Q6_Vw_vmax_VwVw(ea, one), Eb = Q6_Vw_vmax_VwVw(eb, one);
    // Order by exponent: the operand with the larger exponent keeps its significand position.
    const HVX_VectorPred a_big = Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(Eb, Ea));
    const HVX_Vector Mb = Q6_V_vmux_QVV(a_big, ma, mb), Eb_ = Q6_V_vmux_QVV(a_big, Ea, Eb);
    const HVX_Vector Ms = Q6_V_vmux_QVV(a_big, mb, ma), Es = Q6_V_vmux_QVV(a_big, Eb, Ea);
    const HVX_Vector Sb = Q6_V_vmux_QVV(a_big, sa, sb), Ss = Q6_V_vmux_QVV(a_big, sb, sa);
    // Align into the scale where the larger operand sits at bits [3..26] and the low three bits are the
    // guard, round and sticky bits: As = Ms * 2^(3 - diff), with the bits below bit 0 folded into sticky.
    const HVX_Vector diff = Q6_Vw_vsub_VwVw(Eb_, Es);  // never negative
    const HVX_VectorPred wide = Q6_Q_vcmp_gt_VwVw(diff, Q6_V_vsplat_R(3));
    const HVX_VectorPred far = Q6_Q_vcmp_gt_VwVw(diff, Q6_V_vsplat_R(34));
    const HVX_Vector sh = Q6_Vw_vmin_VwVw(
        Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(diff, Q6_V_vsplat_R(3)), zero), s31);
    const HVX_Vector lost = Q6_V_vand_VV(Ms, Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwVw(one, sh), one));
    (void)lost;  // unused in the no-sticky variant
    const HVX_Vector right = Q6_V_vmux_QVV(far, zero, Q6_Vw_vlsr_VwVw(Ms, sh));
    const HVX_Vector up = Q6_Vw_vasl_VwVw(Ms, Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(3), diff), zero));
    const HVX_Vector aligned = Q6_V_vmux_QVV(wide, right, up);
#if defined(ADD_EXACT_MUT) && ADD_EXACT_MUT == 1
    const HVX_Vector sticky = zero;  // variant: no sticky from the shifted-out bits
#else
    const HVX_Vector sticky = Q6_V_vmux_QVV(wide,
        Q6_V_vmux_QVV(far, Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Ms, zero), one, zero),
                      Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lost, zero), one, zero)),
        zero);
#endif
    const HVX_Vector Ab = Q6_Vw_vasl_VwVw(Mb, s3);
    const HVX_Vector As = Q6_V_vor_VV(aligned, sticky);
    const HVX_VectorPred same = Q6_Q_vcmp_eq_VwVw(Sb, Ss);
    const HVX_VectorPred borrow = Q6_Q_vcmp_gt_VwVw(As, Ab);
    const HVX_Vector magnitude = Q6_V_vmux_QVV(same, Q6_Vw_vadd_VwVw(Ab, As),
        Q6_V_vmux_QVV(borrow, Q6_Vw_vsub_VwVw(As, Ab), Q6_Vw_vsub_VwVw(Ab, As)));
    const HVX_Vector result_sign = Q6_V_vmux_QVV(same, Sb, Q6_V_vmux_QVV(borrow, Ss, Sb));
    // A carry out of the significand shifts right by one and keeps the old sticky.
    const HVX_VectorPred carry = Q6_Q_vcmp_gt_VwVw(magnitude, Q6_V_vsplat_R(0x7FFFFFF));
    const HVX_Vector down = Q6_Vw_vlsr_VwVw(magnitude, one);
    HVX_Vector acc = Q6_V_vmux_QVV(carry, Q6_V_vor_VV(down, Q6_V_vand_VV(magnitude, one)), magnitude);
    HVX_Vector E = Q6_Vw_vadd_VwVw(Eb_, Q6_V_vmux_QVV(carry, one, zero));
    // Cancellation: shift left until the leading bit reaches the significand top, never below exponent 1.
    const HVX_Vector left = Q6_Vw_vmin_VwVw(
        Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_Vuw_vcl0_Vuw(acc), Q6_V_vsplat_R(5)), zero),
        Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(E, one), zero));
    acc = Q6_Vw_vasl_VwVw(acc, left);
    E = Q6_Vw_vsub_VwVw(E, left);
    // Round to nearest even at the fixed guard position.
    const HVX_Vector sig = Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(acc, s3), Q6_V_vsplat_R(0xFFFFFF));
#if defined(ADD_EXACT_MUT) && ADD_EXACT_MUT == 2
    const HVX_Vector guard = Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(acc, one), one);  // variant: guard from the round bit
#else
    const HVX_Vector guard = Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(acc, s2), one);
#endif
    const HVX_Vector round = Q6_V_vand_VV(Q6_Vw_vlsr_VwVw(acc, one), one);
    const HVX_Vector stickybit = Q6_V_vand_VV(acc, one);
    const HVX_Vector round_up = Q6_V_vand_VV(guard,
        Q6_V_vor_VV(Q6_V_vor_VV(round, stickybit), Q6_V_vand_VV(sig, one)));
    HVX_Vector m = Q6_Vw_vadd_VwVw(sig, round_up);
#if !(defined(ADD_EXACT_MUT) && ADD_EXACT_MUT == 3)
    const HVX_VectorPred mcarry = Q6_Q_vcmp_eq_VwVw(m, Q6_V_vsplat_R(0x1000000));
    m = Q6_V_vmux_QVV(mcarry, implicit, m);  // variant 3 omits this carry
    E = Q6_Vw_vadd_VwVw(E, Q6_V_vmux_QVV(mcarry, one, zero));
#endif
    // A significand without its implicit bit at exponent 1 is subnormal and carries exponent field 0.
    const HVX_Vector exp_field = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(m, implicit), zero), E, zero);
    HVX_Vector bits = Q6_V_vor_VV(result_sign,
        Q6_V_vor_VV(Q6_Vw_vasl_VwVw(exp_field, s23), Q6_V_vand_VV(m, fracmask)));
    bits = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(E, Q6_V_vsplat_R(254)),
                         Q6_V_vor_VV(result_sign, expfull), bits);  // overflow to infinity
    // Exact cancellation gives +0; a zero operand leaves the other operand unchanged.
    bits = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(acc, zero), zero, bits);
    const HVX_VectorPred a_zero = Q6_Q_vcmp_eq_VwVw(abs_a, zero), b_zero = Q6_Q_vcmp_eq_VwVw(abs_b, zero);
    bits = Q6_V_vmux_QVV(b_zero, a, bits);
    bits = Q6_V_vmux_QVV(a_zero, b, bits);
    bits = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vor_VV(abs_a, abs_b), zero),
                         Q6_V_vand_VV(Q6_V_vand_VV(sa, sb), signmask), bits);
    (void)expfull;
    return bits;
}

#endif
