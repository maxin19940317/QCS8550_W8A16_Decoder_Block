# Exact HVX VTCM Gather LUT (`SWIGLU_VTCM_LUT` & `QK_VTCM_LUT`)

- **Status**:
  - `SWIGLU_VTCM_LUT`: **`RETAIN`** (R12 frozen engineering baseline: MAX `68.974505 -> 62.107474 ms` [`-6.867 ms`], TURBO `69.775677 ms`).
  - `QK_VTCM_LUT`: **`RETAIN` as R14 opt-in experimental candidate** (MAX `62.248620 -> 61.481432 ms` [`-0.767 ms / -1.23%`, `295/400`], TURBO `70.222683 -> 69.039088 ms` [`-1.184 ms / -1.69%`, `345/400`], `QK_WORK 7.1792 -> 6.3351 ms` [`-0.844 ms`], sustained MAX P50 `61.732 ms` / P99 `63.557 ms`).
- **Flags**:
  - `-DDECODER_BLOCK_FIXED_T512_SWIGLU_VTCM_LUT` (`128 KiB` `uint16_t[65536]` table + `4 × 128 B` per-worker VTCM scratch)
  - `-DDECODER_BLOCK_FIXED_T512_QK_VTCM_LUT` (`64 KiB` `uint16_t[32768]` `qk_codes` table + `4 × 128 B` per-worker VTCM scratch)

## Mechanism & Contract

1. **ISA pattern (Hexagon v73 128B HVX)**:
   - Unpack 64 `uint16_t` (or load two 32-lane `int32_t` index vectors), left-shift by `1` for `uint16_t` byte offsets, combine `(hi_off, lo_off)` into `HVX_VectorPair`.
   - Execute `Q6_vgather_ARMWw(vdst, (int)(uintptr_t)vtcm_table, table_bytes - 1, p_off)` into the worker's exclusive 128B VTCM scratch slot (`vtcm_scratch + worker_idx * 64`).
   - De-interleave halfwords with `vl = Q6_Vh_vdeal_Vh(*vdst)` to restore exact lane order before downstream fixed-point arithmetic.
   - Retain `vtcm_scratch == NULL` scalar fallback path and preserve exact fallback materialization (`if (vtcm_scratch) *(HVX_Vector *)lanes = vl;`).
2. **Explicit `worker_idx` slot ownership**: Pass explicit `worker_idx` (`0..3`) rather than deriving slot index from row offset (prevents uneven row-partition slot collision). Reject `worker_idx >= 4`.
3. **Empirical sizing & VTCM page-boundary rule (do NOT blindly copy to small LUTs or ban all `< L1D` tables)**:
   - `SWIGLU_VTCM_LUT` (`128 KiB = 4×` 32 KiB L1D) and `QK_VTCM_LUT` (`64 KiB = 2×` L1D, queried pseudo-randomly by 3 concurrent HVX workers) both exceed L1D capacity AND fit within QCS8550's existing `4.000 MiB` QuRT VTCM page (`2,876,416 B <= 4,194,304 B`, keeping `vtcm_avail_bytes = 4,194,304 B` free).
   - By contrast, `SOFTMAX_VTCM_LUT` (`8.77 KiB` active working set) regressed (`+0.452 ms`, see `failure-cases/softmax-vtcm-lut.md`). Always measure actual table working set, locality, and `HAP_compute_res_query_VTCM` page impact.

## Mandatory Verification Gate

- Real Hexagon v73 simulator (`hexagon-sim --mv73`) with mapped 256 KiB VTCM page:
  1. Exhaustive `hit_bitmap` coverage (`65,536/65,536` for SwiGLU, `32,768/32,768` for QK) across unmodified odd-affine bijections (never overwrite bijection elements with boundary values!).
  2. Direct pre-multiplication raw code comparison against an injective non-saturating table + separate boundary/lane-rotation vector + 128B `0xA5` VTCM guard bands.
  3. 8 mutations caught: 4 raw (`NO_VDEAL`, `BAD_SHIFT`, `HALF_REGION`, `SWAP_COMBINE`) + 4 production kernel (`PROD_NO_VDEAL`, `PROD_BAD_SHIFT`, `PROD_HALF_REGION`, `PROD_SKIP_FB_MAT`).
- Real QCS8550 silicon: `288/288` EXACT vs CPU Oracle across MAX & TURBO `2×ABBA`, plus `HAP_compute_res_query_VTCM` audit.
- Evidence: `evidence/reviews/R12.md`, `evidence/reviews/R13.md`, `evidence/reviews/R14.md`.
