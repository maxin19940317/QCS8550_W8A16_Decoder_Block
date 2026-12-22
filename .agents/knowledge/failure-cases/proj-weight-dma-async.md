# 投影权重异步 DMA 双缓冲（`PROJ_WEIGHT_DMA_ASYNC`）

## 状态与结论

- **分类与决定**：`PERF_REJECT`（R10）
- **工程处置**：维持 `PROJ_WEIGHT_DMA_ASYNC` 为 `REJECT`，保留 `PROJ_WEIGHT_DMA_SYNC` 基线。

## 现象与根因

- 在 QCS8550 MAX/MASK 条件下，`PROJ_WEIGHT_DMA_SYNC` 已将 T512 P50 由 `80.870521 -> 71.461224 ms`（`-9.409 ms`），仅剩约 `~1.68 ms` 暴露的权重传输等待。
- 在此基础上引入异步乒乓双缓冲（`PROJ_WEIGHT_DMA_ASYNC`）反而导致端到端延迟回退，同时增加了 VTCM 占用以及 DMA drain/静默管理复杂度。
- **归因纪律**：不得将未实测的 DDR/AXI 总线竞争宣称为已证实根因（仅属 `HYPOTHESIS`）；本次 `REJECT` 决策直接立足于已观测的端到端性能回退与资源/复杂度代价。

## 复现条件与重开前提

- 除非提出新的调度或资源利用假设，并配套独立的同条件隔离测量计划，否则不得重开。

## 证据来源

- `evidence/reviews/R10.md`

## 防复发门禁

- 异步流水线/双缓冲引入前须先量化当前可隐藏的暴露等待上限，并在真机同条件 `2×ABBA` 中证明端到端净收益，同时满足异步资源静默与生命周期约束。
