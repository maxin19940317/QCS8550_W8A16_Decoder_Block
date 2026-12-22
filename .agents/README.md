# SM8550 / Hexagon HTP NPU Engineering Skill Bundle (v0.3.0)

**Architecture-Unified & Target-Reproducible Edition · 2026-12-21**

面向 SM8550 / QCS8550 Hexagon HTP 的整体分发工程技能包（**Bundle 架构**）。本包以单一工程宪法、正交领域 Skill、确定性脚本与四层知识库构建，支持在目标 QCS8550 平台上完整复现当前 R12–R14 实测结果（单 decoder block；非 Qualcomm 官方规范，不声称整模型吞吐）。

## Bundle 分发与安装契约

- **整体分发（Bundle，非孤立单体 Skill）**：`skills/<name>/SKILL.md` 依赖共享根目录的 `AGENTS.md`、`knowledge/`、`templates/` 与 `tools/`，禁止将单个子 Skill 脱离 `.agents/` 根目录单独复制安装。
- **两层 Skill 分工（17 个 Skill，触发边界已消歧）**：
  - **Tier A — 11 个 SM8550 NPU 领域工程 Skill**（`sm8550-npu-development` 总路由 + `hmx-kernel-engineer`、`hvx-kernel-engineer`、`quantization-engineer`、`qnn-trace-analyzer`、`vtcm-memory-planner`、`npu-performance-engineer`、`npu-power-engineer`、`npu-runtime-engineer`、`npu-verification-engineer`、`npu-code-reviewer`）：负责内核、VTCM、Runtime、性能、功耗热遥测、验证与只读审查。
  - **Tier B — 6 个仓库专用流程 Skill**（`block-optimization`、`block-stability`、`evidence-and-archival`、`numerical-accuracy-comparison`、`qnn-htp-replication`、`qnn-performance-collection`）：负责本仓库双路线参数附录、`artifacts/manifest.sha256` 归档与官方 QNN 目标采集。

## 四层架构

1. **Layer 0 工程宪法**：`AGENTS.md`（6 项正交不变式，无历史补丁段）。
2. **Layer 1 控制面与领域 Skill**：`skills/`（各专业 Skill 均自带 `Done Criteria` 与配套确定性 `scripts/`）。
3. **Layer 2 知识与复现模式**：`knowledge/`（`INDEX.md` 渐进入口、`17` 份 Recipe 含 `reproducible-t512-stack.md`、`23` 份 Failure Case、Runtime/Hardware/Benchmark 标准）。
4. **Layer 3 证据与可变项目状态**：`evidence/`（R2–R14 13 份原样归档、`40` 条实验账本）、`project-state/`（R14 基线/Findings/Backlog；生产默认晋级维持 `BLOCKED`）。

## 确定性工具与自检（Python 标准库 + Android ARM64 C 探针）

- `skills/npu-verification-engineer/scripts/verify_frozen_snapshot.py`：冻结单一源码快照并审计多构建/TSan `0` mismatch。
- `skills/npu-power-engineer/scripts/ondevice_thermal_monotonic.c` + `analyze_sustained_monotonic.py`：真机 `CLOCK_MONOTONIC` `TIMER_ABSTIME` `1.000 Hz` 热遥测采集与同域重叠分析。
- `skills/npu-runtime-engineer/scripts/target_concurrency_vtcm_probe.c`：真机多 PD/多 Session 准入、跨线程 `owner_thread` 防护与 4-worker 并发探针。
- `tools/abba_analyzer.py`、`tools/build_identity_verify.py`、以及保留的原 4 个便携脚本（`profile_tsv.py`、`plan_vtcm.py`、`compare_codes.py`、`trace_summary.py`）。

运行全部自检：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s .agents/tests -v
PYTHONDONTWRITEBYTECODE=1 python3 .agents/tools/build_identity_verify.py --root .agents .agents/manifest.sha256
```
