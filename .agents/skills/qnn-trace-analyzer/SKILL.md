---
name: qnn-trace-analyzer
description: "Analyze Qualcomm QNN HTP OP_TRACE JSON, reconstruct observed execution timelines, inspect tensor encodings and resource overlap, and investigate lowering; use for trace attribution, not hardware utilization claims."
metadata:
  version: "0.3.0"
---

# QNN Trace Analyzer

先读根目录 `AGENTS.md`、共同规范 `../sm8550-npu-development/references/{coding-standard,acceptance}.md`，以及 `knowledge/standards/evidence-contract.md`。不要递归调用总入口。

## 核心流程

1. **Schema 与时钟单位核验**：验证输入 JSON schema/header、事件类型、时钟单位与 capture scope。保留原文件；时钟单位未校准前保留 raw 数值，不猜测 ns 或 ticks，不假定 pid/tid 是物理核心，不把跨版本同名 profile 字段直接当作同一语义。
2. **视图镜像校验与统计**：检查 Overview 与 node views 是否严格镜像（除 pid 外全事件与多重性一致方可去重，否则显式指定 scope）。运行 `scripts/trace_summary.py TRACE.json`（镜像时可用 `--view nodes`，按需 `--events-csv`），区分 `X` duration、`C` counter、`M` metadata；统计每类 sum 与 interval union，明确资源 flags 仅为 trace 标签而非硬件 PMU。
3. **观察到的时间线与依赖重建**：按 node/pid、tid、opid、start/end 与输入输出 metadata 重建观察到的执行序列与真实 completion interval 关键路径。相同 opid 可能重复，仅在 producer 唯一且完成早于 consumer 时标依赖证据；未解析输入不臆断为 external，时间相邻不等于因果依赖。
4. **资源重叠与 Lowering 归因**：分析 HMX/HVX/DMA overlap、wait 与可见 memory counter（不把 lane sum 当 wall，不把 QNN VTCM 峰值当本设备实际可用容量）。基于实际 dims/dtype/encoding 区分事实、推断与未知，不凭 W8A16 输出或算子名称推定 QNN 私有 plane/packing 实现。
5. **同口径对齐对比**：仅在完成时间单位校准、节点映射、编码、shape、同输入与 artifact 绑定后，才将真实 QNN 17 节点 dump 与自研路径做同 scope 对比。

## 交付

原始事件计数、视图与去重依据、时间边界、op/node/lane/resource 统计、依赖证据与 unresolved 数、tensor encoding、未知项及同口径对比边界。
