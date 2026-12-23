# 性能归因规范（V0.3.1）

## 数据收集

记录设备、firmware、SDK/compiler、ELF/build flags、单一冻结源码快照哈希、kernel variant、线程、power/clock/thermal、M/N/K/sequence length、precision、warmup、reps、RPC/acquire/commit 是否计入。

指标：Wall Time、worker summed time、API submit/finish、DMA wait、hardware busy/PMU、Q6 cycles、timer ticks 均分开。只有确认时钟时才换算。19.2 MHz counter：`ms = ticks / 19200`（不是 Q6 Core cycles）。QNN OP_TRACE 时间单位需要独立校准。

## 统计与对照纪律

- 直接使用每次完整调用的实测 elapsed；如无总列，只有确认互斥、同一范围、完整覆盖的阶段才允许逐 rep 求和后统计。
- 对每列分别求 `min / p50 / p95 / max`，独立 p50 不能求和当整体 p50；嵌套字段不得重复计入；跨 worker overlap 用时间区间 union，不直接求和。
- 诊断/插桩构建（`--profile` / `RUNTIME_DIAGNOSTICS`）与正式性能构建严格分开。标记冷启动样本；warmup 策略必须显式，不能事后任意排除慢样本。
- 不把 Q6 utilization、API 提交/等待耗时、QNN Trace event count 当硬件利用率；逻辑字节量不等于物理 DDR 流量。
- **工作负载完整性**：性能晋级须同时评估 Prefill（T512）、单步 T1 Next、以及连续 `short` / `long` Decode 序列级独立会话对照（记录臂前后温度与每序列总耗时）；不得将 Long Decode 的正向偏移未经证实直接归因为噪声。
- **持续热稳态与功耗口径**：持续负载必须采用与工作负载同源的 `CLOCK_MONOTONIC` 绝对定时 `1.000 Hz` 采样（`ondevice_thermal_monotonic` + `analyze_sustained_monotonic.py`），核验 `same_clock_overlap_pct`、`effective_hz`、`missed_deadlines` 与 `read_errors`；USB 连接 ADB 会话的电池净电流仅反映充放电净流，严禁解释为整机或 NPU 功耗。

## 优先诊断

查 actual build path、热点反汇编（软件浮点辅助函数、division、floor、ldexp、spill、call）、fast/fallback 计数、单算子隔离测量。函数符号可能被内联/剥离，实际循环调用点比符号存在更有说服力。

## TSV 与 ABBA 工具

- Profile 分段汇总（**`L` 列表示 KV 长度，规范参数为 `--kv-length`，已禁用 `--layer`**）：
  `python3 .agents/skills/sm8550-npu-development/scripts/profile_tsv.py FILE --frequency-hz 19200000 --rep-min 1 --kv-length 0`
  默认只计算各列独立统计，不推断总耗时。若 FILE 有真实总耗时列，加 `--total-column ELAPSED`；仅当已经确认互斥且完整时使用 `--exclusive PREP,PROJECT,...`。
- 同条件 `2×ABBA` 汇总：使用根目录 `tools/abba_analyzer.py` 处理实际 `steps.tsv`，同一 rep 配对再求统计。
- 详细对照契约见根目录 `knowledge/06-measurement-and-release-gates.md`。不得将请求 corner 当锁频，不得把 pairwise win rate 当统计置信度，不得把独立单因子收益直接相加。
