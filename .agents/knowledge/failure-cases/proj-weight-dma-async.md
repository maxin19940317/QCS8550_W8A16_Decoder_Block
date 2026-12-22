# Asynchronous projection weight DMA (`PROJ_WEIGHT_DMA_ASYNC`) — PERF_REJECT

- **Category**: `PERF_REJECT` (R10)
- **Observed**: On QCS8550 MAX/MASK, `PROJ_WEIGHT_DMA_SYNC` already lowered T512 P50 from `80.870521 -> 71.461224 ms` (`-9.409 ms`) leaving only `~1.68 ms` exposed weight transfer wait; adding async ping-pong double buffering (`PROJ_WEIGHT_DMA_ASYNC`) regressed end-to-end latency.
- **Root-cause discipline**: Do NOT assert unmeasured DDR/AXI contention as proven root cause (`HYPOTHESIS` only). The decision rests on observed end-to-end regression plus increased VTCM footprint and drain/quiescence complexity.
- **Rule**: Keep `PROJ_WEIGHT_DMA_ASYNC` as `REJECT`. Do not reopen unless a new scheduling/resource hypothesis with isolated measurement plan is proposed.
- **Evidence**: `evidence/reviews/R10.md`.
