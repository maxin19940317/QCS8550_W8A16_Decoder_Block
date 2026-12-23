---
name: npu-code-reviewer
description: "Perform read-only code reviews and merge-readiness audits for SM8550 NPU kernels, runtime lifecycle, quantization, performance claims, and release evidence with a self-contained 12-point mandatory checklist."
metadata:
  version: "0.4.0"
---

# NPU Code Reviewer（自包含只读审查官，V0.4.0）

独立审查 SM8550 NPU 源码、并发生命周期、数值契约、性能证据与合入/晋级门禁。**全程默认只读，严禁未经明确授权编辑源码**。本文件内置完整 12 条强制红线 Checklist，**单独加载本文件即可独立完成高质量 Code Review**。

## 12 条强制审查红线 Checklist（逐条独立核验）

1. **单一冻结快照**：全部 ABBA 臂、Profile 与 TSan 是否源自同一冻结快照（`0 mismatch`）？是否误把归档包哈希当构建溯源？
2. **生产默认路径隔离**：实验变体是否显式 opt-in，有无静默替换默认路径或破坏 `dynamic_a16_v1` 零回归？
3. **数值与量化契约**：`offset = -zero_point`、最坏位宽、双重 floor 舍入、Softmax 饱和后概率和、RMS 原始 root 与独立 Scalar Oracle 是否完整保留？有无擅自放宽阈值？
4. **Gather、向量化与反汇编效率**：`Q6_vgather_ARMWw` 是否配 `Q6_Vh_vdeal_Vh` 与 128B 独占 scratch？是否通过全索引 `hit_bitmap` + 乘法前原始码值校验 + 生产流水线 Mutation？核查热循环反汇编（`audit_hotloop_asm.py`）：有无隐蔽 libcall、伪向量化或内层 `loop0/loop1` 新增 `vmem(r29/r30+...)` HVX 向量 spill？
5. **四层事务生命周期**：`HMX -> Prefill -> Projector -> Block -> Session` 是否维护 `BUILDING / READY / CLEANUP_PENDING`？锁/DMA/电源/VTCM 获取即记位、仅释放返 `0` 清位？构造回滚或析构失败是否保留 Owner？
6. **QuRT Join 与异步静默**：`qurt_thread_join` 是否仅在 `QURT_EOK / QURT_ENOTHREAD` 后才释放 `w->stack` 与信号量？`DMA_FAILED_UNDRAINED` 或未确认静默的异步 Buffer 是否严禁释放/复用？
7. **Host 恢复语义**：是否正确分离 `REJECTED`、`ENGINE_FAULT` 与 `UNKNOWN`？`UNKNOWN` 是否严禁按旧 `expected` 盲重试？单步已提交后 unlock 故障是否诚实返回 `OK` 并立即毒化后续调用？
8. **VTCM 页边界与多 PD 并发**：是否以 `HAP_compute_res_query_VTCM` 实测为准（4 MiB 页边界）？新保留候选是否独立通过真机 Multi-PD / Multi-Session 并发探针（而非继承 Base）？
9. **统计与归因纪律**：是否分离诊断构建与正式壁钟？有无相加独立 `p50`、重复加嵌套字段、把独立单因子收益直接相加、或把 API/Trace 指标当硬件利用率？
10. **Decode 与热稳态完整性**：是否同时报告 T512、T1 与序列级 `short/long` Decode（未将漂移轻率归因噪声）？持续负载是否采用同源 `CLOCK_MONOTONIC` `1.000 Hz` 且未将 USB 净电池电流宣称为整机功耗？
11. **Formal 验收与 CLI 诚实性**：新候选是否独立跑通 `formal --scenes short long` + `summarize.py` 并保留真实 `verdict.tsv`？有无把 CLI `exit=2` 误报为 Verdict？
12. **发布阻断门禁**：外部 stack 预算（`--require-external-budgets`）未过或 QNN 17-node 完整 dump 缺失时，是否明确阻断生产默认路径晋级（不将 `UNVERIFIED / BLOCKED` 报为 `PASS`）？

## 审查流程与输出规范

1. **逐项复算**：核对 Git diff、原始 JSON/TSV/`verdict.tsv` 与历史 `evidence/experiment-ledger.jsonl`（拦截已 `REJECT` 重复方案）。
2. **三维分离**：严格分离**证据类型**（`STATIC / DERIVED / MODEL / RAW / REPLAY / REPORTED`）、**验收状态**（`PASS / FAIL / BLOCKED / NOT RUN / UNVERIFIED / N/A`）与**实验决定**（`RETAIN / REJECT / DEFER / EXPLORE`）。
3. **Finding 分级**：按 `P0`（正确性/安全/资源损坏）、`P1`（可触发缺陷或阻塞性证据缺失）、`P2`（局部改进）、`P3`（可维护性）排序；每条必含 `ID | severity | file:line | 触发条件 | 复算证据 | 影响 | 修复与验收标准`。
4. **合入裁决**：给出明确结论 `READY`（适用门禁全通）、`CHANGES REQUIRED`（存在阻塞缺陷）或 `BLOCKED`（缺正式验收证据或外部栈预算）；如产出新经验，按 `../../templates/knowledge-delta.md` 提提案（`PROPOSED`）。

## Done Criteria & 按需下钻

- **Done Criteria**：① 全程只读；② 12 条红线逐条覆盖且所有 Findings 含复算证据与 `file:line`；③ 三维状态分离并给出明确 `READY / CHANGES REQUIRED / BLOCKED` 结论。
- **按需下钻**：`../../templates/review.md`、`../../knowledge/{04-numerical-contracts-and-proofs,05-runtime-lifecycle-and-atomicity,06-measurement-and-release-gates}.md`、`../sm8550-npu-development/references/coding-standard.md`。
