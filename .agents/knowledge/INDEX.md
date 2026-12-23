# 知识体系导航 — 六大领域支柱（V0.6.0）

> 稳定宪法：`AGENTS.md` + 路由 `skills/sm8550-npu-development/references/`。本目录已从 51 份历史碎片重构为 **6 大高内聚第一性原理支柱 + 1 份端到端复现总图**，按任务 **1 跳直达** 完整心智模型（原始历史评审全文归档于仓库 `docs/fixed/review/`）。

| # | 文档 | 核心主题（何时必读） |
| :---: | :--- | :--- |
| **01** | [01-hardware-and-memory-model.md](01-hardware-and-memory-model.md) | SM8550 HMX/HVX/VTCM/DMA 物理边界、4 MiB 页悬崖、L1D vs VTCM、DMA 阶梯 |
| **02** | [02-hmx-and-dataflow-architecture.md](02-hmx-and-dataflow-architecture.md) | W8A16 `Blocks32`、激活复用与 0-spill `ACTPAR`、`CHUNK256` 流水、4-row 128B HVX 写入 |
| **03** | [03-hvx-vector-and-lut-design.md](03-hvx-vector-and-lut-design.md) | HVX 向量化、VTCM Gather LUT 四铁律、Standalone HVX 两代演进与 `audit_hotloop_asm.py` |
| **04** | [04-numerical-contracts-and-proofs.md](04-numerical-contracts-and-proofs.md) | Strict `fp64` vs Native `qf32` 双轨契约、T1 隔离、正交 DUMP 与四大边界反例 |
| **05** | [05-runtime-lifecycle-and-atomicity.md](05-runtime-lifecycle-and-atomicity.md) | 四层 `BUILDING/READY/CLEANUP_PENDING`、QuRT Join/DMA 静默、Commit 原子性与 Host 恢复 |
| **06** | [06-measurement-and-release-gates.md](06-measurement-and-release-gates.md) | 三维状态分离、单快照 `2×ABBA`、`1.000 Hz` 单调热稳态、栈预算与发布门禁 |
| **实操** | [reproducible-t512-stack.md](reproducible-t512-stack.md) | 封版 `c6b0677`（MAX `34.92 ms` Native / `52.01 ms` Strict）端到端构建与复现清单 |

## 配套经验与快照
- **经验复盘**：`../evidence/lessons-learned.md`（五大工程律与思维跃迁）、`../evidence/anti-patterns-checklist.md`（开工前 30 秒 12 条红灯）、`../evidence/experiment-ledger.jsonl`（49 条 `RETAIN/REJECT` 台账）。
- **项目快照**：`../project-state/{baseline.json,findings.json,backlog.md}`。
