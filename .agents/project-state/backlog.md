# R15 starting backlog (snapshot after R14)

First verify current repository, frozen snapshot provenance, and `knowledge/kernel-recipes/reproducible-t512-stack.md`. Preserve immutable R12 baselines (`62.107474 ms` MAX / `69.775677 ms` TURBO) and R11/R10/R9 rollback baselines. R14 hardened Base (`62.313750 ms` MAX / `69.822865 ms` TURBO) and R14 opt-in `QK_VTCM_LUT` (`61.481432 ms` MAX / `69.039088 ms` TURBO) remain experimental candidates (`production: BLOCKED`). `60 ms` P50 is an exploratory R&D budget, never a promise.

1. **Production release blockers (maintainer decision required)**:
   - Establish verified external-symbol stack budgets for SDK/libc calls (`vsnprintf`, `floor`, etc.) so `stack_audit.py --require-external-budgets` can transition from `UNVERIFIED` to audited `PASS` (without relaxing 8192/4096 B limits).
   - Align approved fixed-route flags with the official route build contract so `summarize.py` `build` and `acceptance` gates can pass cleanly.
2. **Remaining T512 hotspot exploration (from R14 clean Base / `QK_VTCM_LUT` profile)**:
   - `PROJECT` (`10.90 ms`), `PREP` (`10.11 ms`: exact root `2.69 ms` + 2.02% fallback `2.19 ms`), `SOFTMAX_WORK` (`6.49 ms`), `QK_WORK` (`6.34 ms` with `QK_VTCM_LUT`), `MIDDLE` (`6.04 ms`), `BIAS_ROPE` (`5.91 ms`), `SWIGLU` (`5.23 ms`), `AV_WORK` (`3.83 ms`), `COMMIT` (`2.73 ms`).
   - Do NOT repeat rejected variants (`DMA_ASYNC`, `PROJ_QKVO_VTCM`, `SOFTMAX_VTCM_LUT`, `RMS_FALLBACK_OPT`, `AV_EPILOGUE_OPT`, `AV_ROW64_OPT`, `EXACT_ROOT_ONCE`, `LUT8`, `GROUP8`, `CHUNK512`, `COPY8`, `full-l2fetch`, single-thread `PROJ_TILE_FUSE`) without a new falsifiable hypothesis.
3. **Battery-only long-duration power/thermal audit**:
   - Extend unified `CLOCK_MONOTONIC` `1.000 Hz` telemetry to 10–30 min battery-powered (non-charging) runs if energy-per-inference signoff is required.
