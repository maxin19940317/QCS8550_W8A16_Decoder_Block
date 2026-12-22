# Softmax VTCM Gather LUT (`SOFTMAX_VTCM_LUT`) — PERF_REJECT

- **Category**: `PERF_REJECT` (R13)
- **Observed**: Moving the variable-length Softmax exp LUT (`4,492` active entries = `8,984 B` / `8.77 KiB` active vs `32 KiB` L1D; `32,768 + 512 B` reserved) to VTCM Gather regressed MAX T512 P50 `62.299401 -> 62.751041 ms` (`+0.452 ms`) and showed `70.473906 -> 70.352214 ms` at TURBO; R14 clean Base profile confirmed `SOFTMAX_WORK = 6.4903 ms` vs R13 `6.942 ms` (`+0.452 ms`).
- **Attribution discipline**: Do NOT claim unmeasured L1D residency or VTCM bank conflicts as proven root cause (`HYPOTHESIS` only), and do NOT turn this negative case into a universal rule banning all `< L1D` tables from VTCM. Always measure actual table size, index distribution, concurrency, and end-to-end 2×ABBA.
- **Evidence**: `evidence/reviews/R13.md`, `evidence/reviews/R14.md`.
