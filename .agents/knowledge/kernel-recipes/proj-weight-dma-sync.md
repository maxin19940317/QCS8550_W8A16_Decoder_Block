# Projection 权重同步 DMA 搬运（`PROJ_WEIGHT_DMA_SYNC`）

- **归属域**：HMX / VTCM / DMA
- **状态**：`RETAIN`（R10 于 QCS8550/kalama、Hexagon v73、SDK `6.6.0.0` 验证通过）
- **编译宏**：`-DDECODER_BLOCK_FIXED_T512_PROJ_WEIGHT_DMA_SYNC`（依赖 `PROJ_PIPELINE` + `PROJ_BLOCKS32`；与 `PROJ_WEIGHT_DMA_ASYNC` 互斥）
- **来源**：`docs/fixed/review/（仓库归档）`、`docs/fixed/review/（仓库归档）`、`docs/fixed/review/（仓库归档）`

## 适用场景

用同步 Hexagon User DMA 替代 CPU 驱动的 HVX `COPY4`，将已打包的 TILE32 Projection 权重从 DDR 搬运至 VTCM。

## 核心实现与不变式

- 在 HMX 执行前，通过同步 Hexagon User DMA（`HAP_user_dma` / `dma_sync`）将已打包的 TILE32 权重分块（每 32 列 slab：`K896 = 28,672 B`，`K4864 = 155,648 B`）搬运至单一 VTCM 权重槽位。
- **缓存与一致性**：DMA 启动前必须对 DDR 源描述符与 payload 执行 `qurt_mem_cache_clean`；在 HMX 读取该 VTCM 槽位前，必须显式等待硬件 DMA 完成。
- **故障与静默语义（`R10/R11/R12/R14`）**：显式维护 DMA 引擎状态机（`DMA_IDLE / DMA_ACTIVE / DMA_FAILED_UNDRAINED`）。若 DMA 等待或排空失败，立即转入 `CLEANUP_PENDING` 并返回 `DECODER_BLOCK_ENGINE_FAULT`（不提交 KV）。

## 数值与内存契约

- **在 DMA 静默状态未获证明前，严禁释放或复用 VTCM 与描述符 Owner**。
- 严禁将 DMA 启动/等待的墙钟周期直接等同于 DDR/AXI 硬件满载利用率。
- 保留 R9 `COPY4` 作为可回退基线。

## 实测收益与限制

- MAX/MASK T512 P50 耗时 `80.870521 -> 71.461224 ms`（较 R9 `COPY4` 降低 `-9.409 ms`）；TURBO/MASK 为 `79.822187 ms`。
- **同步优于异步的原因**：关键路径上暴露的权重搬运等待已压缩至 `~1.68 ms`；异步双缓冲（`PROJ_WEIGHT_DMA_ASYNC`）引入额外同步与尾部开销，导致端到端性能回退（详见 `failure-cases/proj-weight-dma-async.md`）。

## 验证要求

- T512 + T1 相对 CPU Oracle 严格 U16 码值一致（`288/288`），并验证 `short` / `long` 连续 decode 一致性。
- 通过故障注入与变异测试（`FREE_UNDRAINED_OWNER`），确认 DMA 排空失败时严格保留 Owner。
