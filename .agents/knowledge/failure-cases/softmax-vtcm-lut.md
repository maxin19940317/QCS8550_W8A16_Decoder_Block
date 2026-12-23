# Softmax 变长指数表迁移至 VTCM Gather（`SOFTMAX_VTCM_LUT`）

## 状态与结论

- **分类与决定**：`PERF_REJECT`（R13）
- **工程处置**：维持 `REJECT`，不将该变长 Softmax exp LUT 迁入 VTCM Gather。

## 现象与根因

- **实测结果**：将变长 Softmax exp LUT（有效表项 `4,492` 个，即 `8,984 B` / `8.77 KiB` 有效数据，对比 `32 KiB` L1D；预留空间 `32,768 + 512 B`）迁移至 VTCM Gather 后：
  - MAX T512 P50：`62.299401 -> 62.751041 ms`（`+0.452 ms`，回退）。
  - TURBO T512 P50：`70.473906 -> 70.352214 ms`。
  - R14 纯净 Base 剖面确认 `SOFTMAX_WORK = 6.4903 ms`，对比 R13 的 `6.942 ms`（`+0.452 ms`）。
- **归因纪律**：不得将未实测的 L1D 驻留率或 VTCM bank 冲突宣称为已证实根因（仅属 `HYPOTHESIS`），亦不得将该负例泛化为“禁止所有 `< L1D` 查找表进入 VTCM”的绝对规则。

## 复现条件与重开前提

- 若未来表规模、索引分布或并发访问模式发生变化，须结合实测表大小、索引分布、并发度及同工作点端到端 `2×ABBA` 重新评估。

## 证据来源

- `docs/fixed/review/（仓库归档）`
- `docs/fixed/review/（仓库归档）`

## 防复发门禁

- LUT 驻留位置决策必须基于实际表大小、访问分布、并发特征与真机 `2×ABBA` 实测，严禁以未证实的微架构 `HYPOTHESIS` 替代实测或过度泛化负例。
