# AV epilogue manual constant hoisting (`AV_EPILOGUE_OPT` / `AV_ROW64_OPT`) — PERF_REJECT

- **Category**: `PERF_REJECT` (R13 & R14)
- **Observed**:
  - R13 `AV_EPILOGUE_OPT`: `62.295781 -> 62.612708 ms` (`+0.317 ms`, confounded by different source snapshot; rejected).
  - R14 clean single-snapshot `AV_ROW64_OPT` (hoisting multiplier and 11 HVX constant vectors outside the 64-row loop in `av_epilogue_hvx_tile_rows`): MAX 2×ABBA `62.379531 -> 62.180650 ms` (`-0.198881 ms / -0.319%`, `256/400`, `T1: +0.045 ms`, within run-to-run noise).
- **Lesson**: `hexagon-clang -O2` already handles loop-invariant constant hoisting well in `av_epilogue_hvx_tile_rows`; manual source-level hoisting yields no material speedup (`< 0.5%` noise band). Always verify generated disassembly rather than assuming source-level loops recompute constants.
- **Evidence**: `evidence/reviews/R13.md`, `evidence/reviews/R14.md`.
