---
name: qnn-htp-replication
description: Use when analyzing or reproducing Qualcomm QNN HTP execution mapping on QCS8550/SM8550, comparing official QNN with repository routes, or interpreting QNN optrace/profile and HTP skel evidence. Not for collecting, recomputing, or promoting official QNN performance targets (see qnn-performance-collection), for generic dynamic-only optimization, or for whole-model generation.
---

# QNN HTP 执行映射与复刻

## 目标与边界

把本地、可复核的 QNN 运行证据转化为受场景约束的执行映射和可证伪实验。目标是逐步回答“官方实现做了什么、证据能证明什么、下一步如何验证”，而不是仅凭算子名或反汇编宣称恢复了 proprietary kernel。

严格区分：

- **官方 QNN**：Qualcomm QNN runtime、HTP backend、context/graph 和设备运行结果。
- **仓库 fixed route**：`qnn_aligned_fixed_a16_v1`，是仓库自有实现；名字中的 QNN-aligned 不表示调用官方 QNN。
- **仓库 dynamic route**：`dynamic_a16_v1`。优化其代码时另遵守 [block-stability](../block-stability/SKILL.md)；性能假设和资源利用率方法遵守 [block-optimization](../block-optimization/SKILL.md)。

本仓库只覆盖一个 decoder block 的 short/long decode 和 T512 prefill，不得把单 block 或单步结果称为完整模型吞吐。Kernel 数值精度和模型质量是不同结论。

## 恢复上下文

每次开始先读取仓库根目录 `AGENTS.md`、与目标场景直接相关的契约和证据报告，并运行 `git status --short --branch`。保留已有工作区改动；外部输入、模型、state、权重和设备输出必须通过 `artifacts/manifest.sha256` 身份校验。

按问题加载所需模块，不要一次性展开所有历史材料：

| 当前问题 | 按需读取 |
| --- | --- |
| runtime、context、输入或设备是否为同一对象 | [evidence-identity.md](references/evidence-identity.md) |
| 从 optrace / HTP profile 推断节点与硬件映射 | [optrace-and-binary.md](references/optrace-and-binary.md) |
| NPU busy、Q6/HVX/HMX utilization 或跨工具数据比较 | [metrics-and-comparison.md](references/metrics-and-comparison.md) |
| 提出候选、设备 A/B、数值门槛或晋级默认 | [experiment-gates.md](references/experiment-gates.md) |
| 复用 2026-12-15 的既有发现和结论边界 | [case-study-2026-12-15.md](references/case-study-2026-12-15.md) |
| 2026-12-16/12-17 的 P2 候选与 K5 node 级证据（快照，会过期） | [evidence-index-2026-12-16.md](references/evidence-index-2026-12-16.md) |
| 归档与报告对账、manifest 登记与复验、build 清理保护 | [evidence-and-archival](../evidence-and-archival/SKILL.md) |
| 官方 QNN 性能目标的采集、计时复算、归档登记与 `baseline_ms` 晋级 | [qnn-performance-collection](../qnn-performance-collection/SKILL.md) |

通用证据索引：

- [QNN 与 fixed route 证据报告](../../../docs/common/evidence/qnn-aligned-fixed-p1-rerun-20261215.md)
- [Dynamic/QNN P1 A-B-A-B 报告](../../../docs/common/evidence/p1-dynamic-qnn-ab-rerun-20261215.md)
- [仓库架构与路线边界](../../../AGENTS.md)

## 工作流程

1. **定义问题**：区分数值复刻、执行映射、资源利用率和完整调用性能；指定 route、场景、KV 长度、prefill/decode、stateful/reset 语义及所需结论。
2. **绑定证据身份**：先核对 QNN SDK/runtime/skel、context、输入/state、设备和运行参数。身份未绑定时，只能作探索观察，不能归因到目标版本。
3. **解析执行映射**：从 graph node 到 HTP op/resource flags，再到子操作 dtype/shape/cycles；需要时对同身份 skel 做静态分析。逐项标注直接观察、推断和未知。
4. **选择可比指标**：完整调用 wall、QNN accelerator cycles、HTP Resource timeline、SysMon/PMU 分别报告；不同计数域不能直接相除或排序。
5. **提出单一、可证伪候选**：说明预计减少的工作、新增的转换/搬运/同步成本、正确性门槛、性能场景和停止条件。
6. **验证并沉淀**：先过数值与失败语义，再测完整调用；保留原始输出、哈希、命令、设备/时钟状态和统计方法。实验候选使用显式开关，不能静默改变默认。

## 结论用语

每条结论标为：

- **观察**：工具或归档直接记录的值、kernel 名、dtype、shape、resource flag、哈希。
- **推断**：由多个相互独立证据支持，但仍未直接观察运行时调用链的解释。
- **假设**：下一轮实验要证伪的机制或优化方向。
- **未知**：缺少计数器、映射、身份或可比条件；保留未知，不用邻近指标补位。

调用点存在不证明某 graph node 运行过该调用；optrace 的资源标记不证明整个节点由该单元主导；一次 profile 不证明稳定性能；kernel 精度通过不证明模型质量或端到端性能通过。

最终交付至少说明：问题/场景、身份绑定、测量口径、观察与推断、未验证项、下一条实验及其通过/停止门槛。
