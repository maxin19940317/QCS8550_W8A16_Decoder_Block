# 证据索引 — R2–R9 评审快照

> 说明：`evidence/reviews/R*.md` 为历史外部评审原始只读快照，保留原文以确保证据溯源。

以下 8 份评审文件按字节完整复制自历史对话产物，其测试结果与源码行号均对应历史构建。本版本仅复用其已归档结论，不代表新一轮真机复测。原始压缩包、模型/权重、SDK、生产源码、原始输出与 trace 日志未随库分发，因此部分历史引用需结合维护者独立存档核查。`experiment-ledger.jsonl` 索引部分已报告或历史复算的实验，并非记录每次试跑；仅存摘要时可能采用舍入值。严禁合并独立中位数或擅自提升证据等级。`reproduction/` 中的历史探针与复算脚本不作为通用 CLI 使用。

| 评审 | 关键模式与缺陷 |
|---|---|
| [R2](reviews/R2.md) | Blocks32/Q40、fake/real 失配、遗留 API、fallback 统计 |
| [R3](reviews/R3.md) | guard 证明缺口、`ADD_HVX`、QK/AV 优化机会、构建身份 |
| [R4](reviews/R4.md) | RoPE 符号失配、QK/score、AV epilogue、标量软件浮点 |
| [R5](reviews/R5.md) | `NO_STAGE`、spill/blocked SoA、失败原子性 |
| [R6](reviews/R6.md) | 发布竞态、精确开方（exact root）、softmax 饱和、流水线 |
| [R7](reviews/R7.md) | `COPY4`、RMS 值域、Busy/Power Vote、静态栈与实际栈 |
| [R8](reviews/R8.md) | pre-op 值域、会话生命周期、稀疏掩码、功耗与内核解耦 |
| [R9](reviews/R9.md) | workload 权衡、root-once 拒绝、短突发、DMA 可行性 |

台账（Ledger）模式：稳定 `id`、`review`、`name`、`decision`、`metric`、`control_ms`、`candidate_ms`、`scope`、`historical_evidence`、`source`、`notes`，以及可选的配对/T1 指标。`null` 表示无可用数值，绝不填 `0`。旧记录被取代时不得直接修改，应追加引用旧 ID 的新记录。`scope` 为必填项。后续实验须通过模板补全各 arm 身份绑定及原始证据路径/哈希。当前项目状态独立存放。
