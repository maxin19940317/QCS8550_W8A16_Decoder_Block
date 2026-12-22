# Parallel HMX activation packing (`PROJ_ACT_PARALLEL`)

- **Status**: `RETAIN` (R11 verified on QCS8550/kalama, Hexagon v73)
- **Flag**: `-DDECODER_BLOCK_FIXED_T512_PROJ_ACT_PARALLEL` (requires `PROJ_PIPELINE` + `PARALLEL_ROWS`)
- **Measured effect**: MAX/MASK + `DMA_SYNC` T512 P50 `71.461224 -> 68.974505 ms` (`-2.487 ms`).

## Mechanism & Contract

1. Splits `512 × K` INT16 activation packing into HMX tile layout across all 4 Hexagon worker threads (`worker_idx = 0..3`) writing disjoint VTCM activation regions prior to HMX projection consumption.
2. **Publication & visibility**: Workers write strictly disjoint destination slices; full semaphore join barrier completes before Thread 0 starts HMX `mm` consumption. Never publish mutable worker context pointers or free VTCM before all workers join.
3. **Verification boundary**: Fake no-op host stubs are insufficient to prove HVX packing correctness. Must verify with real Hexagon v73 disassembly/execution, TSan host concurrency replay, and real QCS8550 multi-worker execution (`target_concurrency_vtcm_probe` + `288/288` EXACT vs CPU Oracle).

## Evidence

- `evidence/reviews/R11.md`, `evidence/reviews/R12.md`, `evidence/reviews/R14.md`.
