# RMSNorm fallback HVX `vror` reduction (`RMS_FALLBACK_OPT`) — PERF_REJECT

- **Category**: `PERF_REJECT` (R14)
- **Observed (QCS8550 MAX 2×ABBA, single frozen snapshot, 288/288 EXACT)**: `62.296771 -> 62.634817 ms` (`+0.338047 ms / +0.543%`, `118/400`), `paired 68.8416 -> 69.3809 ms` (`+0.539 ms`, `110/400`).
- **Context**: Dedicated `r14-diag-rms-subprofile` measured `42,412 / 2,097,152` fallback lanes (`2.0224%`), `exact_roots = 1024`, `median_crit_root_ms = 2.6932 ms`, `median_crit_fallback_ms = 2.1903 ms`. Replacing the 256B stack store in `rms_fallback_32` with 5 sequential `Q6_V_vror_VR` permutations plus loop-invariant hoisting did not reduce scalar IEEE-754 `double` fallback cost and regressed end-to-end wall time.
- **Evidence**: `evidence/reviews/R14.md`.
