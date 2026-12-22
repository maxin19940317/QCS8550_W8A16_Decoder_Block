---
name: sm8550-npu-development
description: "Route and coordinate SM8550 Hexagon HTP NPU engineering tasks across kernel/VTCM, runtime/DMA, quantization/QNN, performance/power, verification/archival, and read-only code review; use for cross-domain or unclear NPU tasks."
metadata:
  version: "0.4.0"
---

# SM8550 NPU 工程总控路由（V0.4.0）

负责将 SM8550 / QCS8550（Hexagon v73）任务精准路由至唯一主力 Skill，并维护共享编码与验收总纲（`references/`）。仅在存在真实跨域依赖时协作第 2 个 Skill，禁止全量堆叠或递归调用。

## 7-Skill 正交路由表（唯一归口）

| 任务类型 | 唯一主力 Skill |
|---|---|
| HMX/HVX 微核、Packing、Epilogue、VTCM Gather、4 MiB 页规划、Parallel Commit | `npu-kernel-engineer` |
| 四层事务生命周期、QuRT join、DMA 静默、FastRPC/Host 状态机、Multi-PD 并发 | `npu-runtime-engineer` |
| W8A16 量化契约、Scalar Oracle、精度对比、QNN HTP 映射与 OP_TRACE 分析 | `npu-quantization-and-qnn` |
| `2×ABBA`、Profile 归因、Long Decode 对照、1 Hz 持续热稳态、QNN 性能目标采集 | `npu-performance-engineer` |
| 单一冻结快照、Mutation/TSan/Stack 审计、证据归档、SHA-256 校验与发布门禁 | `npu-verification-engineer` |
| 代码审查、合并/晋级门禁裁决（默认只读，不修改源码） | `npu-code-reviewer` |
| 跨域协调或尚不明确归属的 NPU 任务 | 本 Skill（先明确归属再交接） |

## 共同硬红线（所有 NPU 任务必守）

1. 先核实当前源码、编译宏与硬件能力；严格区分 `OBSERVED / DERIVED / HYPOTHESIS / UNKNOWN`，未证实的 SDK/ISA/QNN 私有行为不是事实。
2. 严格分离**证据类型**（`STATIC / DERIVED / MODEL / RAW / REPLAY / REPORTED`）、**验收状态**（`PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A`）与**实验决定**（`RETAIN / REJECT / DEFER / EXPLORE`）。
3. 严禁重复已证伪（`REJECT`）方案，除非提出新可测假设与独立隔离对照计划（先查 `../../evidence/experiment-ledger.jsonl`）。
4. 保持独立 Scalar Oracle、舍入/饱和/alias 与失败原子性；不放宽测试阈值、Stack 预算（`8192/4096 B`）或生产发布门禁；P1 未闭环前严禁晋级生产默认路径。
5. 严格遵守编码规范，发现更高效方案须显式提出评审，不得绕过规范造成文档与实现偏移。

## 配套工具与共享参考

- **Profile 汇总脚本**：`python3 .agents/skills/sm8550-npu-development/scripts/profile_tsv.py FILE --frequency-hz 19200000 --rep-min 1 --kv-length 0`（规范参数为 `--kv-length`）。
- **共享参考（按需查阅）**：`references/{coding-standard,kernel-playbook,numerical-contracts,profiling,acceptance,t512-case-study}.md`、`assets/{change-report,handoff}.md`、`../../knowledge/INDEX.md`。
