# 性能归因规范

## 数据收集

记录设备、firmware、SDK/compiler、ELF/build flags、kernel variant、线程、power/clock/thermal、M/N/K/sequence length、precision、warmup、reps、RPC/acquire/commit 是否计入。

指标：Wall Time、worker summed time、API submit/finish、DMA wait、hardware busy/PMU、Q6 cycles、timer ticks 均分开。只有确认时钟时才换算。19.2 MHz counter: ms=ticks/19200；不是 Q6 Core cycles。QNN OP_TRACE 时间单位需要独立校准。

## 统计

- 直接使用每次完整调用的实测 elapsed；如无总列，只有确认互斥、同一范围、完整覆盖的阶段才允许逐 rep 求和后统计。
- 对每列分别求 min/median/max/p95，独立 p50 不能求和当整体 p50；嵌套字段不得重复计入；跨 worker overlap 用时间区间 union，不直接求和。
- 诊断/插桩构建和正式性能构建分开。标记冷启动样本；warmup 策略必须显式，不能事后任意排除慢样本。
- 不把 Q6 utilization、API 时间、QNN Trace event count 当硬件利用率。逻辑字节量不等于物理 DDR 流量。

## 优先诊断

查 actual build path、热点反汇编（软件浮点辅助函数、division、floor、ldexp、spill、call）、fast/fallback 计数、单算子隔离测量。函数符号可能被内联/剥离，实际循环调用点比符号存在更有说服力。

## TSV 工具

`python3 scripts/profile_tsv.py FILE --frequency-hz 19200000 --rep-min 1 --layer 0`

默认只计算各列独立统计，不推断总耗时。若 FILE 有真实总耗时列，加 `--total-column ELAPSED`；仅当已经确认互斥且完整时使用 `--exclusive PREP,PROJECT,...`。脚本不验证字段语义，不处理跨线程时间区间；分析者需核对实际源码和 Profile 契约。

V0.2.0 扩展：`knowledge/standards/benchmark-contract.md`，使用根 `tools/abba_analyzer.py` 处理实际 steps TSV；同一 rep 配对再求统计。标记 schema、计时边界、实际工作点、输入、profile flags、样本数量、per-arm build/run identity。不得将请求 corner 当锁频，不得把 pairwise win rate 当统计置信度。
