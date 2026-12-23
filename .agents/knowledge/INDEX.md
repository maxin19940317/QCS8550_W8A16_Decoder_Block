# 知识索引 — 渐进式披露（V0.5.0 / R17 封版）

稳定宪法：根目录 `AGENTS.md` + 路由 `references/{coding-standard,numerical-contracts,acceptance,profiling,kernel-playbook}.md`；扩展规范见下文。本索引为按需检索入口，并非要求通读全部评审文档。从单个 Skill 目录出发时，安装根目录为 `../..`；下文路径均相对于安装根目录。仅阅读相关文档并核实证据时效性。Recipe 为经验证的模式/复现指南，不是独立 SDK 二进制。

| 任务 | 阅读文档 |
|---|---|
| 复现当前 R12–R14 QCS8550 结果 | `knowledge/kernel-recipes/reproducible-t512-stack.md`、`project-state/baseline.json` |
| 证据 / 门禁 / 知识更新 | `knowledge/standards/evidence-contract.md`、`release-gates.md`、`knowledge-update.md` |
| Profiling / ABBA / 热稳定性 | `knowledge/standards/benchmark-contract.md` |
| 硬件能力与 VTCM 页粒度 | `knowledge/hardware/sm8550-scope.md` |
| 数值证明义务 | `knowledge/numerical-proofs/guard-proof-obligations.md` |
| Runtime / 所有权 / DMA | `knowledge/runtime-patterns/session-lifecycle.md`、`power-session.md`、`weight-dma-pipeline.md` |

## 内核与工程模式（Recipes，17 项）
- [`reproducible-t512-stack`](kernel-recipes/reproducible-t512-stack.md) — R12–R14 QCS8550 端到端复现栈、编译标志、溯源、正式验收与 1 Hz 持续热稳清单
- [`w8a16-blocks32`](kernel-recipes/w8a16-blocks32.md) — HMX/量化；R2 §4.1；R3–R9 候选演进史
- [`hvx-soa-q40-requant`](kernel-recipes/hvx-soa-q40-requant.md) — HVX/量化；R2 §4.2；R5 §6；R6 §2
- [`guarded-reciprocal`](kernel-recipes/guarded-reciprocal.md) — HVX/量化；R3 §4；R5 §5；R6 §4；R8 §4
- [`hvx-dynamic-error-guard`](kernel-recipes/hvx-dynamic-error-guard.md) — HVX/量化；R6 §4.2；R7 §4.1；R8 §4
- [`rope-sign-lut`](kernel-recipes/rope-sign-lut.md) — HVX；R4 §4.2；R5 §4/§8
- [`qk-score-fusion`](kernel-recipes/qk-score-fusion.md) — HMX/HVX；R3 §7；R4 §6；R6 §6
- [`av-epilogue-hvx`](kernel-recipes/av-epilogue-hvx.md) — HMX/HVX；R2 §3.5；R3 §6；R4 §6
- [`projection-no-stage`](kernel-recipes/projection-no-stage.md) — Runtime/HVX；R5 §5–6；R6 §3
- [`projection-producer-consumer`](kernel-recipes/projection-producer-consumer.md) — Runtime/HMX；R6-P1-01；R7 §3；R9 §6
- [`softmax-saturation-contract`](kernel-recipes/softmax-saturation-contract.md) — HVX/量化；R6-P1-03；R7 §3
- [`hmx-weight-copy4`](kernel-recipes/hmx-weight-copy4.md) — HMX；R7 §2/§5；R9 §7–8（R9 回退基线）
- [`gqa-weight-residency`](kernel-recipes/gqa-weight-residency.md) — HMX/VTCM；R7 §3/§5；R8 §8
- [`hvx-mask-fallback`](kernel-recipes/hvx-mask-fallback.md) — HVX/量化；R8 §4；R9 §3
- [`proj-weight-dma-sync`](kernel-recipes/proj-weight-dma-sync.md) — HMX/DMA；R10 `RETAIN`（`80.87 -> 71.46 ms`）
- [`proj-act-parallel`](kernel-recipes/proj-act-parallel.md) — HMX/HVX/Runtime；R11 `RETAIN`（`71.46 -> 68.97 ms`）
- [`vtcm-gather-lut`](kernel-recipes/vtcm-gather-lut.md) — HVX/VTCM；R12 `SWIGLU_VTCM_LUT`（`68.97 -> 62.11 ms`）与 R14 `QK_VTCM_LUT`（`62.25 -> 61.48 ms` MAX，`70.22 -> 69.04 ms` TURBO）

## 失败与已拒绝案例（Failure / Rejected Cases，24 项）
- [`native-qf32-and-hvx-pack4`](failure-cases/native-qf32-and-hvx-pack4.md) — `CORRECTNESS / PERF_PATTERN`；R16–R17（HVX `trunc→floor` 负整数修正、AV `int32` 溢出界、BOS `fp32` 相消、4-row 128B 写与 False Sharing）
- [`single-thread-tile-fusion`](failure-cases/single-thread-tile-fusion.md) — `PERF_REJECT`；R5 §6.3
- [`fixed-rms-guard`](failure-cases/fixed-rms-guard.md) — `CORRECTNESS`；R3 §4
- [`rms-root-oracle-drift`](failure-cases/rms-root-oracle-drift.md) — `CORRECTNESS`；R6-P1-02
- [`softmax-pre-saturation-sum`](failure-cases/softmax-pre-saturation-sum.md) — `CORRECTNESS`；R6-P1-03
- [`projection-publish-race`](failure-cases/projection-publish-race.md) — `CORRECTNESS`；R6-P1-01；R7 §3
- [`rope-mixed-sign-lut`](failure-cases/rope-mixed-sign-lut.md) — `CORRECTNESS`；R4-P1-02；R5 §8
- [`group8`](failure-cases/group8.md) — `PERF_REJECT`；R7 §5；R9 §8
- [`chunk512`](failure-cases/chunk512.md) — `PERF_REJECT`；R7 §5；R9 §8
- [`copy8`](failure-cases/copy8.md) — `PERF_REJECT`；R9 §8–10
- [`full-l2fetch`](failure-cases/full-l2fetch.md) — `PERF_REJECT`；R7 §5；R9 §8
- [`exact-root-once`](failure-cases/exact-root-once.md) — `PERF_REJECT`；R9 §3.2
- [`mask-t1-tradeoff`](failure-cases/mask-t1-tradeoff.md) — `TRADEOFF`；R9 §3.1
- [`swiglu-lut8`](failure-cases/swiglu-lut8.md) — `PERF_REJECT`；R8 §8.2
- [`rms-intermediate-overflow`](failure-cases/rms-intermediate-overflow.md) — `PROOF_GAP`；R7-P1-01；R8 §4
- [`legacy-blocks32-api`](failure-cases/legacy-blocks32-api.md) — `CORRECTNESS`；R2-P1-01；R3 §2
- [`busy-destroy-vote`](failure-cases/busy-destroy-vote.md) — `LIFECYCLE`；R7-P1-02/03；R8 §5
- [`av-gqa-residency-mixed`](failure-cases/av-gqa-residency-mixed.md) — `DEFER`；R8 §3/§8
- [`proj-weight-dma-async`](failure-cases/proj-weight-dma-async.md) — `PERF_REJECT`；R10
- [`cleanup-owner-loss`](failure-cases/cleanup-owner-loss.md) — `CORRECTNESS/LIFECYCLE`；R11–R13（4 层 `BUILDING/READY/CLEANUP_PENDING` 已于 R14 闭环）
- [`softmax-vtcm-lut`](failure-cases/softmax-vtcm-lut.md) — `PERF_REJECT`；R13（`+0.452 ms` MAX）
- [`proj-qkvo-vtcm-page-cliff`](failure-cases/proj-qkvo-vtcm-page-cliff.md) — `PERF/RESOURCE_REJECT`；R14（`vtcm_avail_bytes: 4 MiB -> 0 B`）
- [`rms-fallback-vror-opt`](failure-cases/rms-fallback-vror-opt.md) — `PERF_REJECT`；R14（`+0.338 ms` MAX）
- [`av-manual-hoist-opt`](failure-cases/av-manual-hoist-opt.md) — `PERF_REJECT`；R13 & R14（`-0.199 ms`，位于噪声区间内）

## 经验沉淀与可变项目快照

- `evidence/lessons-learned.md`（R2–R17 五大工程律与思维升级复盘）、`evidence/anti-patterns-checklist.md`（开工前 30 秒 12 条红灯速查卡）、`evidence/experiment-ledger.jsonl`（49 条结构化 `RETAIN/REJECT` 台账）；原始历史评审全文统一归档于仓库 `docs/fixed/review/`。
- `project-state/baseline.json`、`findings.json`、`backlog.md`：项目快照（`production: BLOCKED`），使用前须先核实。
- `templates/` 用于实验清单、交接、评审与知识变更提案；`tools/` 仅提供可移植校验工具；`evals/` 为建议的 Agent 行为回归集，不代表实测 Agent 性能。
