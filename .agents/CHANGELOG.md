# Changelog

## 0.6.0 — 2026-12-23（`.agents/knowledge` 六大第一性原理支柱重构）

- **51 份碎片 → 8 份高内聚体系**：彻底移除 6 个旧嵌套子目录（`failure-cases/`、`kernel-recipes/`、`hardware/`、`numerical-proofs/`、`runtime-patterns/`、`standards/`）共 49 份按事件打补丁的历史便利贴，用系统架构师视角重组为 6 大正交领域支柱（`01-hardware-and-memory-model`、`02-hmx-and-dataflow-architecture`、`03-hvx-vector-and-lut-design`、`04-numerical-contracts-and-proofs`、`05-runtime-lifecycle-and-atomicity`、`06-measurement-and-release-gates`）+ 平铺 `reproducible-t512-stack.md` + 极简 `INDEX.md`，强/弱 Agent 均可 1 跳直达完整心智模型。
- **全链路零断链同步**：同步更新 6 个主力 `SKILL.md`、4 份 `references/`、`baseline.json`、`test_v02.py` 与 `.agents/manifest.sha256`。

## 0.5.0 — 2026-12-23（R17 封版）

- **封版实测基线与双契约复现栈**：`project-state/baseline.json` 与 `knowledge/kernel-recipes/reproducible-t512-stack.md` 同步至封版 `c6b0677`：默认 3-macro 硬件原生 HVX `qf32` 栈 MAX **`34.923 ms`** / TURBO **`38.327 ms`**（60s `1.000 Hz` `CLOCK_MONOTONIC` 持续压测零降频，Short/Long Decode `18/18` 与 `next.k/v` 逐字节 `0 diff`）；显式 `-DDECODER_BLOCK_FIXED_T512_STRICT` 严格 `fp64` 参考栈 MAX **`52.012 ms`**（较 R15 `59.952 ms` 净降 `-7.94 ms`）。
- **实验台账与反例沉淀**：`evidence/experiment-ledger.jsonl` 新增 9 条 R15–R17 实证记录（6 项 `RETAIN`：激活打包 0-spill、Plan B 7 项栈、QK 4-row、Softmax 4-row、Input/KV HVX、Strict 栈；3 项 `REJECT`：`PROJ_NATIVE_QF32`、`QK_NATIVE_CLAMP`、`R17-RMS-INTERLEAVE`）；新增 `knowledge/failure-cases/native-qf32-and-hvx-pack4.md`（HVX `trunc→floor` 负整数修正、AV `int32` 溢出界、BOS `fp32` 尾数相消、4-row 128B HVX 写与 4-way False Sharing）。
- **审计工具硬化**：`audit_hotloop_asm.py` 补齐空输入/缺失函数非零退出与嵌套硬件循环按唯一 packet 地址去重（`R16-P2-02`）。
- **`.agents/evidence/` 去流水账重构**：移除 22 份约 470 KB 的重复历史评审全文（`reviews/R2..R17.md`，原件保留于 `docs/fixed/review/`）与一次性旧复算日志（`reproduction/`、`case-index.md`），收敛为 `lessons-learned.md`（五大工程律与思维升级复盘）、`anti-patterns-checklist.md`（12 条红灯速查卡）与 `experiment-ledger.jsonl`（49 条防重复踩坑台账）。

## 0.4.0 — 2026-12-22

- **17 → 7 高内聚架构收敛（面向强/弱 Agent 均 1 跳可执行）**：将原 17 个细分/重叠 Skill 收敛为 7 个职责正交（MECE）的自包含主力 Skill（`sm8550-npu-development`、`npu-kernel-engineer`、`npu-runtime-engineer`、`npu-quantization-and-qnn`、`npu-performance-engineer`、`npu-verification-engineer`、`npu-code-reviewer`），每个主力 Skill 直接内联 8–12 条必守硬红线 Checklist、脚本命令与 `Done Criteria`；`npu-code-reviewer` 内置 12 条强制审查红线，单文件即可独立高质量执行 Code Review。
- **零资产丢失归口迁移**：全部 7 个确定性脚本（`profile_tsv.py`、`plan_vtcm.py`、`compare_codes.py`、`trace_summary.py`、`target_concurrency_vtcm_probe.c`、`ondevice_thermal_monotonic.c`、`analyze_sustained_monotonic.py`、`verify_frozen_snapshot.py`）与全部专题 `references/` 无损归口至对应主力 Skill，`knowledge/` 40 份配方/案例完整保留。
- **全面中文化与规范同步**：统一 58 份活跃知识/规范/模板为一致中文；同步升级 `sm8550-npu-development/references/` 6 份共享参考至 R15 实战版；新增 `test_docs_cli_and_references_no_drift` 文档防漂移测试；修复 `profile_tsv.py` 规范 `--kv-length` 契约并硬化真机并发与 1 Hz 单调热稳态探针。

## 0.3.0 — 2026-12-21

- 吸收 R10–R14 实证成果与维护者授权升级，目标为使任意工程师/Agent 可在 QCS8550/SM8550 目标平台上完整复现当前结果（R12 冻结基线 `62.107474 ms` MAX / `69.775677 ms` TURBO；R14 硬化 Base `62.313750 ms` MAX / `69.822865 ms` TURBO；R14 `QK_VTCM_LUT` 实验候选 `61.481432 ms` MAX / `69.039088 ms` TURBO）。
- 新增 4 份 Kernel/Reproduction Recipe（总计 17 份）：`proj-weight-dma-sync`（R10）、`proj-act-parallel`（R11）、`vtcm-gather-lut`（R12 `SWIGLU_VTCM_LUT` + R14 `QK_VTCM_LUT`）与 `reproducible-t512-stack`（完整构建旗标、冻结快照、正式验收与 1 Hz 持续热遥测复现流程）。
- 新增 6 份 Failure/Rejected Case（总计 23 份）：`proj-weight-dma-async`、`cleanup-owner-loss`、`softmax-vtcm-lut`、`proj-qkvo-vtcm-page-cliff`、`rms-fallback-vror-opt`、`av-manual-hoist-opt`。
- 升级 `weight-dma-pipeline.md`、`session-lifecycle.md`、`sm8550-scope.md`、`benchmark-contract.md`：固化四层 `BUILDING/READY/CLEANUP_PENDING` 非冗余回滚、`HAP_compute_res_query_VTCM` `4 MiB` 页步进悬崖、单 HMX 上下文准入、单一冻结快照零偏差校验、正式 `short+long` 场景分离与 `CLOCK_MONOTONIC` `TIMER_ABSTIME` `1.000 Hz` 热遥测规范。
- 归档 R10–R14 Review/Handoff（总计 13 份），实验账本扩展至 40 条，更新 `project-state/{baseline.json,findings.json,backlog.md}` 至 R14 快照（生产默认晋级维持 `BLOCKED`）。

## 0.2.0 — 2026-12-20

- 从实际 v0.1.0 升级；原 8 Skills 和四个脚本 API 保留，元数据版本更新。
- 新增 runtime/power/verification，扩展 router 与 AGENTS，证据、门禁、决策分维度。
- 13 Recipes、17 Failure Cases、数值/硬件/Runtime/benchmark/release/knowledge delta 文档；八份 R2–R9 Review 原样归档，历史证据不升级为本次验证。
- 28 条选定实验记录、R9 基线/Findings/Backlog；增加模板、ABBA 及 SHA-256 验证工具和测试。
- 取消把 lane-level fallback 视为无条件首选：按成本实测选择。精确 root、post-saturation sum、publish immutable、unknown completion、power cleanup 与栈外部预算成为强制检查。
- 保留旧安装发现路径；升级新增共享根目录，必须一起合并。尚未发布生产 Kernel，DMA/完整 qf32 证明/正式 device acceptance 仍待项目验证。

## 0.1.0

- 初版 router + 7 专业 Skills；共享规范、数值契约、性能、acceptance；4 个 Python 工具；10 个行为 eval 场景。
