---
name: npu-code-reviewer
description: "Review SM8550 NPU kernel and runtime changes for correctness, quantization, memory safety, resource lifetime, real vectorization, performance regressions and evidence; use for review or merge-readiness assessments, default read-only."
metadata:
  version: "0.3.0"
---

# NPU Code Reviewer

先读根目录 `AGENTS.md`、共同规范 `../sm8550-npu-development/references/{coding-standard,acceptance}.md`，以及 `knowledge/standards/{evidence-contract,release-gates}.md`。审查默认只读，仅在用户明确要求修复时编辑代码并在修改后重新验收。

## 审查流程（默认只读）

1. **溯源与范围核实**：核对 Git diff、编译宏、实际调用链与单一源码快照哈希；验证全部 ABBA 臂、Profile 与 TSan 源自同一源码快照（`0` mismatch），绝不把归档包哈希一致等同于构建溯源一致，绝不把未启用实验宏当生产路径。
2. **正确性与事务安全优先**：依次审查数值边界（bias/rounding/位宽/饱和后求和/RMS 原始 root 与 domain）、内存与别名（alignment/padding/tail/alias/guard band）、并发与四层资源生命周期（`BUILDING/READY/CLEANUP_PENDING`、锁获取即记位、构造/析构清理失败保留 Owner、`FAILED_UNDRAINED` 禁释放、Host `REJECTED/ENGINE_FAULT/UNKNOWN` 分离）。
3. **性能归因与硬件现实性**：审查热路径 libcall、伪向量化、寄存器 spill、VTCM `HAP_compute_res_query_VTCM` 页边界悬崖、同步与 fallback 占比；核实独立 Stage 剖分未被子采样插桩或淘汰特性污染，未测微架构原因须标 `HYPOTHESIS`。
4. **证据定级与门禁复算**：逐项复算原始 JSON/TSV/Verdict；核验 Gather 全索引 `hit_bitmap` 与 Mutation、TSan、真机并发、`formal --scenes short long` 真实 `verdict.tsv`、统一单调时钟 `1.000 Hz` 遥测与严格 `--require-external-budgets` Stack 审计。严格分离证据类型、验收状态与实验决定，不因本轮未重跑将已闭环缺陷误判 FAIL，也不在缺证据时判 PASS。
5. **结构化 Finding 分级**：按 `P0`（正确性/安全/资源损坏）、`P1`（可触发缺陷或阻塞性证据缺失）、`P2`（有证据的局部改进）、`P3`（可维护性）排序；每条包含 `ID / severity / file:line / 触发条件 / 证据 / 影响 / 修复与验收要求`，使用 `templates/review.md` 与 Knowledge Delta 提案。
6. **合入与晋级结论**：输出 `READY`（适用门禁全通）、`CHANGES REQUIRED`（存在明确阻塞缺陷）或 `BLOCKED`（缺正式验收证据或外部栈预算）；不越权宣称生产发布授权。

## 交付与 Done Criteria

- **配套模板**：`../../templates/review.md`、`../../templates/knowledge-delta.md`。
- **Done Criteria**：① 全程只读（除非用户显式授权修复）；② 全部 Findings 含 `ID / severity / file:line / 触发条件 / 复算证据 / 修复验收`；③ 三维分离证据类型、验收状态与实验决定，给出明确合入结论（`READY / CHANGES REQUIRED / BLOCKED`）。
