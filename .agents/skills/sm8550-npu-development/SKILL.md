---
name: sm8550-npu-development
description: "Route and coordinate SM8550 Hexagon HTP NPU engineering tasks across HMX, HVX, quantization, QNN trace, VTCM, profiling, runtime concurrency, power and verification; use for cross-domain or unclear NPU tasks, or when explicitly requested."
metadata:
  version: "0.3.0"
---

# SM8550 NPU Development — 系统架构控制面

本入口负责将 SM8550 / Hexagon HTP 工程任务路由至正交的专业领域 Skill，并统一工程闭环与知识检索。共同规范唯一来源：[coding-standard.md](references/coding-standard.md)、[numerical-contracts.md](references/numerical-contracts.md)、[acceptance.md](references/acceptance.md)、[profiling.md](references/profiling.md)、[kernel-playbook.md](references/kernel-playbook.md)。遵守根目录 `AGENTS.md`。显式指定专业 Skill 时直接按其流程执行，不递归调用本入口。

## 1. 领域路由表（按交付目标单选主 Skill）

| 交付目标 / 问题域 | 主 Skill | 按需协作 Skill |
|---|---|---|
| HVX 向量算子、定点 Epilogue、RMSNorm/RoPE/Softmax/SwiGLU、VTCM Gather | `hvx-kernel-engineer` | `quantization-engineer`、`vtcm-memory-planner` |
| HMX GEMM、权重数据流、并行 Activation Packing、Readback 与融合 | `hmx-kernel-engineer` | `hvx-kernel-engineer`、`vtcm-memory-planner` |
| 量化契约、位宽/舍入/饱和证明、精度分歧定位 | `quantization-engineer` | `hvx-kernel-engineer`、`hmx-kernel-engineer` |
| QNN OP_TRACE 时间线重建、Lowering 与资源重叠分析 | `qnn-trace-analyzer` | `npu-performance-engineer` |
| VTCM 生命周期、对齐、硬件页边界审计、DMA 暂存与驻留 | `vtcm-memory-planner` | `hmx-kernel-engineer`、`npu-runtime-engineer` |
| 瓶颈定位、干净/子采样 Profile、`2×ABBA` 实验与归因 | `npu-performance-engineer` | 对应热点领域 Skill |
| FastRPC/Worker 流水线、四层生命周期、异步完成与错误恢复 | `npu-runtime-engineer` | `vtcm-memory-planner`、`npu-verification-engineer` |
| DCVS、TURBO/MAX 工作点、单调时钟 1 Hz 热遥测与持续稳定性 | `npu-power-engineer` | `npu-runtime-engineer`、`npu-performance-engineer` |
| Oracle/Mutation、单一源码快照、TSan、Stack 审计与正式发布门禁 | `npu-verification-engineer` | `quantization-engineer`、`npu-code-reviewer` |
| 只读代码审查、证据定级与合入/晋级评估 | `npu-code-reviewer` | `npu-verification-engineer`、相关领域 Skill |

阅读对应 sibling 的 `../<name>/SKILL.md` 即可按需协作，不要全量加载或相互递归。

## 2. 知识检索与项目状态对齐

从本目录向上两级为 `.agents/` 安装根目录（`../..`）：
- **模式与反例**：按任务查阅 `knowledge/INDEX.md`，仅加载相关 Recipe 与 Failure Case；复现当前目标平台完整栈直接查阅 `knowledge/kernel-recipes/reproducible-t512-stack.md`。
- **实验账本**：动手优化前先查 `evidence/experiment-ledger.jsonl`，避免重复已 `REJECT` 方案。
- **可变项目快照**：若为当前 SM8550 仓库，读取 `project-state/{baseline.json,findings.json,backlog.md}` 并与当前工作区源码快照对齐（不把历史快照直接当成现行事实；跨项目不得直接继承数值、宏或发布状态）。
- **知识演进**：按 `knowledge/standards/knowledge-update.md` 提交 Knowledge Delta 提案，经维护者审批后合入，不擅自修改既定门禁。

## 3. 统一六阶段工程闭环

1. **Discover**：核实当前源码、Git 状态、编译宏、目标设备/SDK、shape/dtype/量化契约、失败语义、独立 Oracle 与冻结基线。
2. **Diagnose**：分离事实、推导、假设与未知；查实验账本与 Failure Case，定义单因子可证伪假设、最小隔离实验与回退路径。
3. **Implement**：仅在授权范围内实现；保留独立 Oracle 与失败原子性；冻结单一源码快照（`0` mismatch）后再进入构建与验证。
4. **Verify**：运行 Host/Simulator/TSan、边界/尾部/全索引/Mutation、Stack 审计与目标并发回归；严格保持原精度契约与正式门禁。
5. **Measure**：同条件真机 `2×ABBA`（诊断构建与无插桩性能构建分离），覆盖 Prefill、Decode 与联合 workload；持续负载采用统一单调时钟热遥测。
6. **Deliver**：按 [change-report.md](assets/change-report.md) 与 [handoff.md](assets/handoff.md) 交付，三维分离证据类型、验收状态与实验决定，如实报告未验证项与阻断条件。

## 4. 跨域交接契约

交接时明确传递：目标任务、冻结源码与输入证据路径、实际编译 variant、shape/encoding、前置条件、Oracle、预期输出、已测/未测矩阵与剩余风险。每个任务保持单一负责人，最终统一验证，不将各子模块估计收益直接相加。
