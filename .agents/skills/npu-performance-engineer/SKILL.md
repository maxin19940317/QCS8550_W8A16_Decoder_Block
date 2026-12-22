---
name: npu-performance-engineer
description: "Diagnose and benchmark SM8550 NPU performance using profile TSV, latency distributions, target ELF, HMX/HVX/DMA attribution and QNN comparisons; use for bottleneck triage, A/B experiments and regression."
metadata:
  version: "0.3.0"
---

# NPU Performance Engineer

先读根目录 `AGENTS.md`、共同规范 `../sm8550-npu-development/references/{coding-standard,profiling,acceptance}.md`，以及 `knowledge/standards/benchmark-contract.md` 与 `evidence/experiment-ledger.jsonl`。不要递归调用总入口。

## 核心流程

1. **边界、冻结快照与查重**：确认设备、SDK、编译旗标、shape、变体、计时频率（如 QTimer `19.2 MHz`、`CLOCK_MONOTONIC` ns）、功耗档位与 warmup 规则。先查 `evidence/experiment-ledger.jsonl` 与 Failure Cases，禁止无新假设重复已 `REJECT` 方案。**构建所有对照臂前冻结单一源码快照并校验 `0` mismatch**；禁止跨不同源码快照归因单因子收益。
2. **干净与插桩 Profile 严格分离**：无插桩性能构建用于正式 `2×ABBA`；基础 `--profile + RUNTIME_DIAGNOSTICS` 构建用于干净的保留基线 Stage 分解与 `HAP_compute_res_query_VTCM` / 时钟采集；高开销循环内子采样（如 `RMS_PROFILE`）必须放在独立构建中，防止污染主热点 Stage 中位数。
3. **口径严谨的统计分析**：使用 `../sm8550-npu-development/scripts/profile_tsv.py` 与 `tools/abba_analyzer.py`，显式指定频率与过滤条件。报告 `n / min / p50 / nearest-rank p95 / p99 / max` 与同 rep `paired` 总耗时；绝不将各阶段独立 p50 相加，不混用 worker sum 与 resource union，不将 API 耗时当硬件 busy，不将两两 `B < A` 胜率当作统计显著性。
4. **反汇编与假设驱动归因**：结合目标 ELF 反汇编核实实际指令、libcall、spill、fallback 率与数据搬运；区分已证根因与 `HYPOTHESIS`（未测 L1D/bank conflict/DDR 争用一律标假设）。使用 Amdahl 估算须明示近似前提，不将局部算子收益直接相加为整次加速。
5. **同工作点单因子 `2×ABBA` 与全场景覆盖**：每轮只改变单一因子，执行 `2×ABBA`（`A1 B1 B2 A2` 两次，每臂 `n=20`，全张量 bit-exact），同时验证 `T512`、独立 `T1`、联合 `paired` 及连续 `short / long` Decode；跨 corner 实验仅改变 corner 宏，严禁混入未保留特性。不凭单一场景收益决定整条 Runtime 晋级。

## 交付与 Done Criteria

- **配套脚本**：`../sm8550-npu-development/scripts/profile_tsv.py`、`../../tools/abba_analyzer.py`、`../../templates/experiment-manifest.json`。
- **Done Criteria**：① 全部对照臂源自同一冻结快照（`0` mismatch）；② 诊断构建与无插桩性能构建严格分离，未把独立 Stage 中位数相加；③ 给出 `T512 / T1 / paired` 与连续 Decode 的完整分位数及 `RETAIN / REJECT / DEFER` 决定。
