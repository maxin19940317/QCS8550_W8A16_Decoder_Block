# Changelog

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
