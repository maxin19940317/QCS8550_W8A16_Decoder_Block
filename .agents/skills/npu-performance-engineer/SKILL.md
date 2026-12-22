---
name: npu-performance-engineer
description: "Diagnose and benchmark SM8550 NPU performance, power, and sustained thermal stability using single-snapshot 2xABBA, profile TSV attribution, sequence-level Long Decode comparisons, unified CLOCK_MONOTONIC 1 Hz telemetry, and QNN target collection."
metadata:
  version: "0.4.0"
---

# NPU Performance & Power Engineer（基准 / 归因 / 热稳态，V0.4.0）

负责 SM8550/QCS8550 的瓶颈定位、单因子 `2×ABBA` 对照、Decode 序列级评估、统一单调时钟 `1.000 Hz` 持续热稳态与 QNN 官方性能目标采集。本文件自包含核心红线，单文件加载即可执行。

## 必守硬红线 Checklist（逐项核对）

- [ ] **单一冻结快照**：所有 ABBA 臂与 Profile 构建必须源自同一冻结源码快照（`verify_frozen_snapshot.py` `0 mismatch`）；严禁跨源码快照归因单因子收益。
- [ ] **诊断与性能构建严格分离**：`--profile` / `RUNTIME_DIAGNOSTICS` 仅用于分段归因，绝不作为正式壁钟性能结论。
- [ ] **禁止统计造假与错误相加**：不相加独立分位数（各阶段 `p50` 之和 ≠ 整次 `p50`）；不重复相加嵌套字段；**绝不将两项独立单因子优化收益直接相加**（叠加组合必须单独 `2×ABBA` 实测）。
- [ ] **单位与硬件利用率纪律**：19.2 MHz counter 换算 `ms = ticks / 19200`（非 Q6 cycles）；严禁把 API 提交/等待耗时、Q6 占用率或 Trace 覆盖率宣称为硬件利用率，严禁把逻辑字节量等同于物理 DDR 流量。
- [ ] **全工作负载评估**：晋级决策须同时评估 Prefill（T512）、单步 T1 Next 与序列级独立会话 `short/long` Decode（记录臂前后温度与每序列总耗时）；不得将 Long Decode 偏移轻率宣称为噪声。
- [ ] **统一单调时钟 `1.000 Hz` 热稳态**：持续负载必须采用与工作负载同源的 `CLOCK_MONOTONIC` + `TIMER_ABSTIME` 采样，核验 `same_clock_overlap_pct`、`effective_hz`、`missed_deadlines` 与 `read_errors`；严禁跨时钟域拼凑或稀疏采样冒充稳态。
- [ ] **供电口径诚实**：USB 连接 ADB 会话的电池净电流仅反映充放电净流，**严禁解释为整机或 NPU 功耗**；严禁未经授权修改设备频率或权限。
- [ ] **目标定位**：探索预算（如 60 ms P50）仅作研发方向，不作性能承诺；保留历史冻结基线（R9–R15）不得覆盖。

## 核心工作流与配套脚本

1. **Profile 分段统计**：`python3 .agents/skills/sm8550-npu-development/scripts/profile_tsv.py FILE --frequency-hz 19200000 --rep-min 1 --kv-length 0`（`L` 列为 KV 长度，仅接受 `--kv-length`）。
2. **`2×ABBA` 配对分析**：`python3 .agents/tools/abba_analyzer.py MANIFEST.json`（同 rep 配对 T512 / T1 / paired，校验 arm 顺序与 `ok==1`）。
3. **持续热稳态采集与分析**：使用 `.agents/skills/npu-performance-engineer/scripts/ondevice_thermal_monotonic.c` 采集，并用 `python3 .agents/skills/npu-performance-engineer/scripts/analyze_sustained_monotonic.py RPC.tsv THERMAL.tsv META.json --kind T512` 汇总。

## Done Criteria & 按需下钻

- **Done Criteria**：① 单快照 `2×ABBA` 全张量 `288/288 EXACT`；② 同步报告 Prefill / T1 / 序列级 Decode 与热遥测；③ 明确给出 `RETAIN / REJECT / DEFER` 决定与限制声明。
- **按需下钻**：`../../knowledge/standards/benchmark-contract.md`、`../../knowledge/kernel-recipes/reproducible-t512-stack.md`、`../../project-state/baseline.json`。
