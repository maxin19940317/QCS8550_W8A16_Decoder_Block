# SM8550 / Hexagon HTP NPU 工程技能包（v0.4.0）

**7-Skill 高内聚自包含架构 · 2026-12-22**

面向 SM8550 / QCS8550 Hexagon HTP 的工程技能包（**Bundle 架构**）。从 v0.3.0 的 17 个细分 Skill 收敛为 **7 个职责正交（MECE）、单文件 1 跳可执行的自包含主力 Skill**，在保持单一事实源的同时大幅降低路由复杂度，使强/弱 Agent 都能稳定守住底线，并可在目标 QCS8550 平台完整复现 R12–R15 实测结果（单 decoder block；非 Qualcomm 官方规范，不声称整模型吞吐）。

## 7 个高内聚主力 Skill

| # | Skill | 归口职责 | 配套确定性脚本 |
|---|---|---|---|
| 1 | `sm8550-npu-development` | 总控路由、编码规范总纲 | `scripts/profile_tsv.py` |
| 2 | `npu-kernel-engineer` | HMX/HVX 内核、VTCM Gather、4 MiB 页感知规划、Packing/Epilogue/Commit | `scripts/plan_vtcm.py` |
| 3 | `npu-runtime-engineer` | 四层事务生命周期、QuRT join、DMA 静默、Host 状态机、Multi-PD 并发 | `scripts/target_concurrency_vtcm_probe.c` |
| 4 | `npu-quantization-and-qnn` | W8A16 数值契约、Scalar Oracle、Gather 全索引校验、QNN 映射与 OP_TRACE | `scripts/compare_codes.py`、`scripts/trace_summary.py` |
| 5 | `npu-performance-engineer` | `2×ABBA`、Profile 归因、Long Decode 对照、1 Hz 统一单调热稳态、QNN 性能采集 | `scripts/ondevice_thermal_monotonic.c`、`scripts/analyze_sustained_monotonic.py` |
| 6 | `npu-verification-engineer` | 单一冻结快照 `0 mismatch`、Mutation/TSan/Stack 审计、证据归档与发布门禁 | `scripts/verify_frozen_snapshot.py` |
| 7 | `npu-code-reviewer` | 独立只读审查官（内置 12 条强制红线 Checklist + `P0–P3` 裁决） | 模板 `templates/review.md` |

## 四层架构

1. **Layer 0 工程宪法**：`AGENTS.md`（6 项正交不变式）。
2. **Layer 1 7 个自包含主力 Skill**：`skills/`（各主力 Skill 直接内联 8–12 条硬红线 Checklist、脚本命令与 `Done Criteria`）。
3. **Layer 2 知识与复现模式（按需下钻）**：`knowledge/`（`INDEX.md`、`17` 份 Recipe、`23` 份 Failure Case、硬件/数值/Runtime/基准/发布标准）。
4. **Layer 3 证据与可变项目状态**：`evidence/`（R2–R14 13 份评审快照、`40` 条实验台账）、`project-state/`（生产默认晋级维持 `BLOCKED`）。

## 运行全部自检

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s .agents/tests -v
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest tests/common/unit/test_profile_tsv.py -v
PYTHONDONTWRITEBYTECODE=1 python3 .agents/tools/build_identity_verify.py --root .agents .agents/manifest.sha256
```
