# Projection weight synchronous DMA (`PROJ_WEIGHT_DMA_SYNC`)

- **Status**: `RETAIN` (R10 verified on QCS8550/kalama, Hexagon v73, SDK `6.6.0.0`)
- **Flag**: `-DDECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC` (requires `PROJ_PIPELINE` + `PROJ_BLOCKS32`; mutually exclusive with `PROJ_WEIGHT_DMA_ASYNC`)
- **Measured effect**: MAX/MASK T512 P50 `80.870521 -> 71.461224 ms` (`-9.409 ms` vs R9 COPY4); TURBO/MASK `79.822187 ms`.

## Mechanism & Contract

1. Replaces CPU-driven HVX `COPY4` DDR→VTCM staging of packed TILE32 weight chunks (`K896 = 28,672 B`, `K4864 = 155,648 B` per 32-col slab) with synchronous Hexagon User DMA (`HAP_user_dma` / `dma_sync`) into the single VTCM weight slot before HMX execution.
2. **Cache & coherence**: Clean/invalidate DDR source descriptors and payloads (`qurt_mem_cache_clean`) before DMA kick; wait for explicit hardware DMA completion before HMX reads the VTCM slot. Do not treat DMA kick/wait wall ticks as full DDR/AXI hardware utilization.
3. **Failure & quiescence (`R10/R11/R12/R14`)**: Track DMA engine health (`DMA_IDLE / DMA_ACTIVE / DMA_FAILED_UNDRAINED`). If DMA wait/drain fails, transition to `CLEANUP_PENDING`, return `DECODER_BLOCK_ENGINE_FAULT` (non-committing KV), and **never free or reuse VTCM/descriptor owners while DMA quiescence is unproven**.
4. **Why synchronous beat async**: Exposed weight transfer wait dropped to `~1.68 ms`; async double-buffering (`PROJ_WEIGHT_DMA_ASYNC`) added synchronization/tail overhead and regressed end-to-end (see `failure-cases/proj-weight-dma-async.md`). Retain R9 `COPY4` as rollback baseline.

## Verification

- Exact U16 code parity (`288/288` vs CPU Oracle on T512 + T1) and `short`/`long` continuous decode parity.
- Fault-injection + mutation tests (`FREE_UNDRAINED_OWNER`) verifying owner retention when DMA fails to drain.
- Evidence: `evidence/reviews/R10.md`, `evidence/reviews/R11.md`, `evidence/reviews/R14.md`.
