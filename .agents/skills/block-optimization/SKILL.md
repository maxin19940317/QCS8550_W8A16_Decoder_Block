---
name: block-optimization
description: "Repository-workflow SOP for decoder-block route parameter docs (dynamic_a16_v1 or qnn_aligned_fixed_a16_v1) when documenting route-level optimization campaigns. For Hexagon HMX/HVX/VTCM/DMA kernel optimization or 2xABBA profiling triage, prefer sm8550-npu-development / npu-performance-engineer. Not for numerical comparison verdicts or QNN HTP mapping."
---

# Decoder Block 优化实验与知识沉淀

按本流程把优化从猜想推进到可复现结论，并把实验结果转化为后续可复用的工程知识。不得把局部探针、profile 子段或一次成功运行当作完整优化结论。

路线差异由参数层承载：先判定 route，再读 [route-dynamic](../block-stability/references/route-dynamic.md) 或 [route-fixed](../block-stability/references/route-fixed.md)。改动生产代码时同时遵守 [block-stability](../block-stability/SKILL.md)。

## 开始前：恢复已有知识

1. 判定 route 与场景（short decode、long decode、T512 prefill、prefill 后 decode）。不得把一个场景的收益外推到其他场景。
2. 读对应路线附录，确认默认实现、显式开关、验收契约与已知陷阱。
3. 运行 `git status --short --branch`，保留所有既有改动。不要在源码变化期间构建或采集成对结果。
4. **确认候选是否已有记录，再决定是否重做。** 索引不靠记忆，按下列规则现查：
   - 列举 `docs/dynamic/evidence/`、`docs/fixed/evidence/`、`docs/common/evidence/` 与对应 `plans/`、`specs/`，按算子名、候选名或开关名筛选文件名。
   - 读候选报告的首段确认范围与身份，再读结论状态（晋级、拒绝、未晋级、撤回）；不要只看标题。
   - 归档侧用 `artifacts/manifest.sha256` 找对应条目；报告与归档的对应以报告内登记的 SHA-256 核对为准，不以文件名推断。
   - 只被 `artifacts/manifest.sha256` 登记、但没有对应报告的归档，只能作为可复算的原始证据，**不能**当作已有结论引用；见 [evidence-and-archival](../evidence-and-archival/SKILL.md)。
5. 将历史记录视为特定源码、构建、输入和设备条件下的证据，不视为当前实现的保证。优先复算有归档的记录；身份不匹配或无法复算时，不沿用其结论。

常见入口（示例，不是全集，使用前仍按第 4 条现查）：

- dynamic 的 T512 阶段预算总纲：[2026-12-11 计划](../../../docs/dynamic/plans/2026-12-11-t512-qnn-performance-plan.md)
- dynamic 的 HMX 投影收益边界：[hmx-projection-probe](../../../docs/dynamic/evidence/hmx-projection-probe.md)
- dynamic 的淘汰记录示例（端到端可能否决微内核下界）：[t512-fp16-attention-rejected](../../../docs/dynamic/evidence/t512-fp16-attention-rejected.md)
- CDSP 时钟与投档：[dsp-clock](../../../docs/common/evidence/dsp-clock.md)
- dynamic 的 DDR/PMU 探针：[run_device.sh](../../../tests/dynamic/probes/bandwidth_probe/run_device.sh)、[summarize.py](../../../tests/dynamic/probes/bandwidth_probe/summarize.py)

## 1. 建立可证伪的优化假设

1. 明确目标场景与 route，并记录待优化段在整次调用中的占比、调用次数、工作量和交接成本。先用当前 profile 和完整调用 wall 找瓶颈。
2. **估算该瓶颈的硬件上限和剩余空间，再提出方案。** 至少区分：
   - 理论峰值：由目标芯片/指令、数据类型、并行单元数和可达到的工作频率推导；逐项写明来源和假设。理论峰值不是可持续性能。
   - 实测可持续上限：用同设备、同投档/资源状态的微基准或可用硬件计数器测 compute 与内存吞吐；HMX 计时覆盖实际完成而非异步命令发射。注明温控、DCVS、核心/总线频率、缓存热度和采样区间。先核对下节列出的计数器能力，不得假设所有单元都有硬件利用率计数。
   - 当前利用率：对真实 workload 计算有效操作数/字节数、吞吐、算术强度及可比硬件上限。把 pack、搬运、同步、读回、尾部和派发分别列出，不能把它们算进“纯算力”后又漏出完整调用成本。
   - 用 roofline 估算算子下界：`P <= min(P_sustained, B_sustained × I)`，其中 `I = operations / bytes`；等价地，`T_compute >= operations / P_sustained`、`T_memory >= bytes / B_sustained`。只有计算与搬运在实际实现中重叠时才用两者的 `max`；若依赖顺序串行，按顺序相加，并加入 dispatch、同步、转换等不可避免成本。
   - 端到端下界：按真实依赖和互斥分段构造关键路径；不可把并行/嵌套区间当串行相加。若只加速一个独立热点、其他时间与调度保持不变，可用 `T_total_best_case ≈ T_total_current - T_hot_current + T_hot_floor` 作乐观估算。明确最大可能节省 `(T_total_current - T_total_best_case) / T_total_current`；这个估算不是实际收益预测。
   - 不确定性：若没有可比的持续上限、实际频率或阶段边界，标为“未知”，先设计测量；不得拿厂商标称峰值、别的设备测值或未经同步的计数直接当作当前上限。
3. 若乐观上限下可节省的时间仍不足以满足预设目标，停止该方向或缩小/改写目标；若潜在收益足够，再写单条可证伪假设：  
   `瓶颈/原因 → 候选改变 → 预期节省的工作 → 预计新增成本 → 上限/剩余空间 → 验证判据`
4. 定义通过门槛和停止门槛。门值从对应路线的 acceptance 契约读取（dynamic：[acceptance.json](../../../contracts/dynamic/acceptance.json) 与 [说明](../../../contracts/dynamic/acceptance.md)；fixed：[qnn_aligned_acceptance.json](../../../contracts/fixed/qnn_aligned_acceptance.json)）。阶段预算、探针门槛和正式验收门槛分开记录。
5. 若没有可复算的同场景基线，先建立基线，不进入优化结论。基线身份必须与当前默认实现一致：核对 backend 号、`build-identity.txt` 的 route/flags 与记录的投影实现；不一致时标为 `不确定`，不得沿用为当前默认的基线。

## 获取当前方案的资源利用率

先报告能被观测的量，再报告估算值；两者不可混称。

### 统一利用率口径

对有 active-time 与 clock 观测的计算资源，按以下口径计算有效利用率：

```text
利用率_eff = 有效时间比 × 有效频率比
           = (T_active / T_window) × (f_eff / f_ref)
```

- `T_window` 是完整调用中用于评估该资源的墙钟窗口；`T_active` 是同一窗口内该资源实际 active 的时间。
- `f_eff` 是 active 期间的时间加权有效频率；`f_ref` 是明确声明的参考频率（例如该资源的可达上限）。报告中同时给出两个原始比率和参考频率来源，不能只报乘积。
- 频率变化时用 `U_eff = ∫active f(t)dt / (T_window × f_ref)`；不能拿窗口外的最高频率代替 active 期间频率。
- 只有 active 时间和有效频率都能由计数器/同步采样获得时，才报告此硬件利用率。缺一项就分别报告已知项，并将 `利用率_eff` 标为“不可计算”。
- DDR/外存带宽利用率优先用实测 `workload_Bps / sustainable_Bps`；除非同时有内存控制器 active-time 与有效频率计数，否则不要把计算单元的“时间比 × 频率比”公式套用成 DDR 带宽利用率。

### CDSP 整体活动估算（sysMon 可支持，不代表 HMX）

1. [CDSP sysMon 汇总脚本](../../../tests/common/probes/dsp_clock/summarize_block.py)以 `MPPS > threshold`（默认 50）把采样窗口分成 busy/idle，并统计 busy 样本上的 `QDSP6 clk`。它提供的是阈值定义的 **CDSP 整体 busy-time proxy**，不是 HMX active-time counter。
2. 可按同一组 busy 样本计算：
   - `CDSP_busy_time_ratio = Σ(sample_period where MPPS > threshold) / T_window`
   - `CDSP_frequency_ratio = weighted_mean(QDSP6_clk on busy samples) / f_ref_Q6`
   - `CDSP_util_proxy = CDSP_busy_time_ratio × CDSP_frequency_ratio`
3. 报告 MPPS 阈值、采样周期、窗口、busy/idle 秒数、busy Q6 加权频率和 `f_ref_Q6`。阈值 50 是当前脚本的分类参数，不是硅片定义的绝对 active 边界；必要时做阈值敏感性对照，并将结果标为“MPPS 阈值口径的 CDSP 利用率估算”。
4. `HVX MPPS` 即使可用也不能代表 HMX 活动；Q6 busy 样本只表明 CDSP 在忙，不能区分该时间用于 HVX、HMX、调度、拷贝还是同步。

### DDR/外存带宽（仓库已有采集方法）

1. 查阅 [bandwidth probe](../../../tests/dynamic/probes/bandwidth_probe/run_device.sh) 和 [汇总脚本](../../../tests/dynamic/probes/bandwidth_probe/summarize.py)。设备端使用 `sysMonApp profiler --q6 cdsp`，对齐 probe 输出的 qtimer 起止时间，汇总 `AXI_RD_BW`、`AXI_WR_BW`、`QDSP6 clk` 和 `Measured BIMC`。报告读、写带宽与有效采样窗口；不要把 BIMC 时钟当作带宽。
2. 该探针的顺序读模式测 CDSP 的 DDR 顺序读取能力；产品 block 模式使用探针生成的合成权重/输入。它可做硬件/模式基线，不等同于真实模型输入的完整调用采集。
3. 要算实际调用利用率，必须在同设备、同构建/投档、同工作负载下，同步采 sysMon 与完整调用；按 qtimer 时间窗求读写平均带宽，再与相同读写方向、访问模式和频率条件下的可持续带宽基准比较：
   - `DDR_read_util = workload_read_Bps / sustainable_read_Bps`
   - `DDR_write_util = workload_write_Bps / sustainable_write_Bps`
   - 读写并发时，只有基准也测了同样并发模式，才可报告 aggregate utilization。
   - 若比率超过 100%，先检查采样窗、计数单位、并发读写口径或基准是否匹配；不要直接截成 100%。
4. 证据中出现的单设备顺序读观测值不是 DDR 标称峰值，也不能直接作为所有调用的分母。每次采集都应在目标设备和目标投档下重测或说明基准不匹配。
5. 探针中的 `weight_GBps` 是逻辑权重字节数除以执行时间的推算；它不是 AXI 实际流量，不能替代 sysMon 的 `AXI_RD_BW`/`AXI_WR_BW`。

### PMU 双层 profiling（获取 HVX/HMX/Q6 资源活动）

SM8550 的 Hexagon DSP PMU 可用于系统级和算子级 profiling。每次性能优化都先确认当前 SDK/设备暴露的事件名、计数单位、作用域、权限、计数器数量和是否 multiplex；不要从未经核实的 API 名称猜测事件语义。dynamic 的首测与事件编号复测记录见 [hmx-hvx-pmu-profile](../../../docs/dynamic/evidence/hmx-hvx-pmu-profile.md) 与 [事件编号复测](../../../docs/dynamic/evidence/hmx-hvx-pmu-profile-sysmon-event-rerun.md)。

1. **系统级**：在完整调用窗口运行 `sysMonApp profiler --q6 cdsp --duration <秒>`，先确认 `debugLevel`、Q6 版本和 parser 版本；确认本 SysMon 版本记录了哪些事件映射。SysMon `pmu_events.txt` 的事件码与 HAP/ITRACE 宏 ID 属于不同命名空间，不能把前者直接传给 `HAP_user_pmu`。将调用 qtimer 起止与 `post_processed_metrics.csv` 对齐；保留原始 bin、parser 输出、设备/build identity 和各计数器原始值。未找到与公开事件表的交叉映射前，只能称为“本 SysMon 版本的事件映射”，不能称为已确认的原始 event ID。
2. 公开手册给出的 `C_HVX_ACTIVE / C_total × 100%` 类公式必须先核对 event ID 与 API 命名空间；分子、分母还必须同窗、同计数域和周期基准。
3. SysMon 自带的 utilization 比率是工具定义的 activity ratio，**不是**本节的 `U_eff`，也不是相对峰值吞吐的占比。`MPPS > threshold` 仍只是 CDSP busy-time proxy，不能替代 HMX_ACTIVE 或 HVX_ACTIVE。
4. **算子级**：在 DSP 的 MatMul/projection、Attention、FFN 等边界读取 PMU/周期计数；每个算子单独记录执行周期、相关单元 active cycles、数据量和工作量。HMX 异步任务必须等待完成/读回后再结束计时；同时区分 kernel cycles、等待/调度时间和完整算子 wall。`HAP_user_pmu` 不可从 unsigned PD 调用；先确认实际 runner 的 PD 类型和签名路径。SysMon 系统级采集可观察 unsigned workload，但不因此获得算子边界归因。
5. 按本节统一口径计算 `U_eff = active_time_ratio × active_frequency_ratio`。若 PMU 直接给 active cycles，必须按计数器文档换算成该窗口的 active time，并用同一 active 区间的有效频率；Q6/HVX 的忙碌时间不能代替 HMX active time。HMX clock 字段为 0 或缺失时，保留 PMU activity ratio，但将 `U_eff` 标为“不可计算”；不得据 activity ratio 推断 HMX 峰值算力还剩多少。
6. **关联分析**：系统级数据回答整次调用里哪些单元忙、运行频率和内存压力；算子级数据定位忙碌时间由哪些算子贡献、每个算子是否达到该单元的持续吞吐。对齐同一输入、执行件、设备、采样窗口和投档后，再把算子计数映射到端到端 profile；检查各算子时间与完整 wall 的包含/重叠关系，不能重复累加。
7. 如果该设备/SDK 当前无法读取某个事件或频率，才将该项标为“本次不可观测”；其他已读取的系统级资源数据仍照常报告。事件无效、频率无效、算子 PMU 不可用必须分别记录，不能互相代替。

### PMU 不可用时的 HMX 吞吐代理

1. 用生产 tile/数据类型/累加路径统计实际 HMX 操作数；在同一设备和 HMX 资源状态下测已完成的 HMX 微基准时间（显式包含同步/读回），计算 `effective_HMX_ops_per_s = useful_ops / completed_seconds`。
2. 只有当微基准覆盖相同 tile、K 循环、操作数格式、读回方式和频率状态时，才计算 `HMX_throughput_ratio = effective_HMX_ops_per_s / measured_sustained_HMX_ops_per_s`。将它标为“相对微基准吞吐比”，不可称为 PMU 利用率或硬件 busy 百分比；不同形状、温度、频率或 HMX 配置要重新测。

### 交付资源利用率表

每个目标场景至少填写：

| 指标 | 来源 | 结果与判读 |
| --- | --- | --- |
| Q6 与 BIMC 时钟、DCVS/投档 | 目标调用时段内的 sysMon/HAP/pcycles | 实测值、变化范围；明确 HMX clock 是否可读 |
| CDSP 利用率估算 | sysMon MPPS busy-time × busy 样本 Q6 频率比 | 写明 MPPS 阈值与 `f_ref_Q6`；不能归因到 HMX |
| DDR AXI 读/写带宽 | qtimer 对齐的 sysMon | workload 读/写 B/s、基准 B/s、比率、基准是否同条件 |
| SysMon 原生 HVX/HMX activity ratio | parser PMU 事件与 Q6 load | 保留工具定义的分子/分母；不要冒称 `U_eff` 或峰值吞吐利用率 |
| HVX/HMX/Q6 利用率（时间比 × 频率比） | PMU active-time/cycles + 同窗有效频率 | 按单元分别报告原始比率、事件定义、参考频率和乘积 |
| 算子级效率/瓶颈 | 算子边界 PMU/周期计数 + 操作数/字节数 | MatMul/Attention/FFN 等分项；分开 compute、memory、wait/dispatch |
| HMX 相对微基准吞吐比 | PMU 不可用时：操作数计数 + 完成同步微基准 | 明确这是吞吐代理，不是 PMU 利用率或硬件 busy 比率 |
| VTCM/本地数据搬运量 | 代码计数、tile 数、对齐字节数 | 标记为逻辑流量；没有总线计数时不称实际带宽 |
| 证据缺口 | 未开放的硬件事件/不同测试条件 | 标出“未知/不可观测”及获取所需工具或下一次测量 |

如果本次采集拿不到某个单元的 PMU active-time/频率事件，则对该单元报告“本次不可观测”并列出替代代理；不能将其他单元的活动计数移作替代。不要用单一百分比概括整个方案资源利用率。

## 2. 设计公平实验

开始构建前固定并记录：

- 同一源码快照、构建工具/SDK、设备和输入；记录 build identity、必要依赖哈希、输入 manifest 身份。
- 控制组和候选组使用相同参数、worker 数、运行场景及测试边界；除目标开关和由它产生的执行件差异外，共享源码/依赖哈希必须一致，所有构建差异必须可解释。
- 候选保持显式构建开关，不改默认路径。多个优化组合前，先分别验证单项，再单独测组合交互。开关必须先加入 `scripts/build.sh` 白名单，且不得违反路线附录列出的依赖与互斥关系。
- 预热次数、采样数、交替顺序、性能投档和判定统计量在采样前冻结。优先在同一采集窗口按 AB/BA 交替运行控制与候选；不能交替时反转运行顺序并标记为诊断或 ADVISORY。
- 分别冻结并核验每臂的 build identity。若构建后源码/依赖哈希变化，或配对采样的设备身份、输入、测试边界改变，作废受影响的配对，不拼接不同快照的结果。
- 实验报告必须同时给出“硬件上限/理论下界、当前实测值、剩余可提升空间、假设来源和置信度”；无法量化时明确给出下一项测量，不以“可能受限于硬件”作结论。

区分证据层级，并只作该层级允许的推论：

| 证据层级 | 可以回答 | 不可以据此声称 |
| --- | --- | --- |
| 数学推导/操作数计数 | 上界、工作量或资源可行性 | 实际设备收益 |
| host 单测/模拟器 | 算术、边界、调度、失败处理是否符合测试 | 真机 wall、设备频率下的收益 |
| 微内核/局部 probe | 下界、单算子行为、局部数据布局成本 | 完整 block 的加速或模型质量 |
| profile 完整调用 | 归因与瓶颈迁移 | 无埋点的最终 wall |
| 无 profile 完整设备调用 | 对应设备、输入、构建和场景的 wall | 未测场景、持续运行、功耗或模型质量 |
| formal 结果包与复验 | 契约覆盖的正式结论 | 契约未测项目或其他设备结论 |

测量规则：

- 性能以完整调用 wall 为主，按场景单独统计；包含范围必须与基线一致。性能数据按每次样本计算，再对样本取预先声明的统计量。
- profile 只用于归因，另用无 profile 执行件测 wall。分段边界变化时，先重新定义互斥顶层区间。
- 互斥分段按**每个样本先求和，再对总和取中位数**。不要先对各列分别取 p50 再相加。
- 嵌套子段、并行 worker 的累计线程时间和外层墙钟不能重复相加；worker 时间之和不是 wall。
- 异步 HMX 计时必须包含完成同步/读回，不能只计命令发射。权重布局、pack、搬运、读回、恢复、尾部处理和派发等待不得因方便而漏出端到端边界。
- 记录每臂样本、顺序、warmup、p50/min/max 和原始时间戳；设备未锁频或两臂环境不一致时标记 ADVISORY，并说明可能的混杂因素。

## 3. 先过正确性门，再比较性能

每个候选在跑性能前，先定义并通过与改动对应的正确性检查：

1. **精确候选**：对照标量/当前可信实现做逐位或逐字节比较；覆盖合法极值、尾块、对齐边界和累加范围。用静态上界证明窄累加安全，不以当前输入“碰巧没溢出”代替证明；不安全 lane/tile 保留正确 fallback。
2. **近似候选**：读取对应路线的 acceptance 数值门，按契约要求检查每行 hidden relative L2 和 max_abs、超限行数；按契约检查 K/V 字节或码值、后续 decode 和末态状态。测试有限性、溢出/饱和和舍入边界。不得把一条路线的门线套到另一条路线。
3. **因果与状态**：对未来输入做扰动，确认此前 hidden/KV 不变、未来输出确有变化；验证失败不提交输出/KV 长度，合法重试与干净调用一致。
4. **资源与构建**：检查入口与 worker 栈预算、scratch/VTCM 容量、资源获取/释放和异步完成语义；不同 build flags 的结果不可混作同一候选。跨路线改动还要验证另一条路线默认产物未变。
5. 准确性通过只表示 kernel/block 数值门通过，不表示模型质量通过。

正确性失败时，停止性能晋级。保留最小复现、失败输入/边界和原始日志；修复后先重跑对应正确性用例。

## 4. 按证据做晋级、拒绝或继续

对每个候选指定且只指定一个当前状态：

- `未验证`：尚无对应测试或可复算结果。
- `诊断通过`：局部/模拟器检查通过，尚未完整设备验证。
- `数值通过`：指定路径的数值与状态门通过；不代表性能通过。
- `性能候选`：同口径 A/B 有收益，但正式验收、重复性或其他场景回归尚未完成。
- `已晋级`：正确性、完整调用收益、回归、构建身份和契约验收均满足，默认路径及文档已同步。
- `拒绝`：候选在已定义的正确性或性能门失败；记录失败原因和适用条件，禁止无新证据重复接入。
- `不确定`：身份、样本、设备状态或计时边界不足以判断；修复实验设计后重测，不把它记为胜负。

做决定时：

1. 先看候选是否通过正确性和资源门；未过即拒绝或修复，不能用性能收益抵消。
2. 再看同口径无 profile 完整调用 wall，而非单 kernel、profile 子段或理论下界。
3. 核对收益是否超过预先定义的门槛和样本波动；分析其他场景是否回退、额外内存/栈/功耗风险是否可接受。
4. 阶段门槛未达时，解释差额并更新最佳已验证路径；只有假设仍可证伪且有预算空间才进入下一轮。
5. 证据不充分就标记 `不确定` 或 `性能候选`，不得晋级或更新正式基线。
6. 晋级前保留显式候选开关并与默认执行件复验；正式验收通过后再更新默认、验收契约、基线及相关文档。任何基线/门槛变更都要给出依据和复算方法。
7. 引用已有归档作为基线时，再次确认其 backend、route、flags 与当前默认实现一致；不一致不得作为当前默认的基线。

## 5. 把每轮结果沉淀为知识

每次实验结束（成功、失败或无结论）都更新证据记录：单路线实验写入 `docs/<route>/evidence/`，跨路线对照写入 `docs/common/evidence/`；若仅完成计划，更新对应 plan 的状态，不把计划写成结果。保留原始输出、源码/构建身份和可复验脚本；外部输入与设备输出遵守 manifest 规则。归档与报告的对账见 [evidence-and-archival](../evidence-and-archival/SKILL.md)。

证据记录至少填写：

```text
问题/目标场景与 route：
当前状态与基线身份：
假设及预先定义的通过/停止门槛：
硬件约束类别、理论峰值与来源：
实测可持续 compute/带宽上限、运行频率/资源状态：
当前有效吞吐/利用率、端到端下界与最大剩余空间：
上限估算的假设、置信度和待测项：
唯一变化因素/构建开关：
输入、设备、SDK、源码与执行件身份：
正确性测试与结果：
测量边界、预热/采样/顺序、原始样本与统计方法：
完整调用收益/回退及场景差异：
结论状态（使用上方状态之一）：
失败分类、已排除的假设、未覆盖项：
复验命令、归档路径与哈希：
下一步实验或不应重复的做法：
```

按失败类型修正知识，而不是只写“失败”：

- `正确性失败`：记录最小失败条件、误差/状态传播路径，增加回归测试或输入边界检查。
- `完整调用变慢`：与局部成本对照，记录新增 pack/搬运/同步/调度/回读开销，重新估算瓶颈；不能凭 probe 速度继续晋级。
- `测量不确定`：记录设备漂移、非交替顺序、身份变化、profile 语义变化或样本不足；修正采集方法后重测，不把无效样本作为候选输赢。
- `上限估算失效`：记录理论峰值与真实频率/带宽/完成吞吐的差异、漏计的串行段或被忽略的搬运/同步成本；重算 roofline/Amdahl 下界，再决定继续、缩小范围或停止。
- `资源/构建失败`：区分候选缺陷与环境/依赖问题；保留构建日志、身份和资源状态，不改成静默回退。
- `预算不可行`：登记剩余差距、已验证的最佳路径和停止理由；不要重复同一假设，除非新增证据改变了前提。

若一次实践暴露了可跨任务复用的新规则（例如新的计时陷阱、数值边界或安全 fallback），同步更新本 Skill 或对应路线附录的对应步骤，并链接到可复验的证据；若只是某一候选的局部结果，只更新该主题 evidence，不把单次观察泛化成通用规则。

## 结束时输出

简洁报告 `route 与目标场景`、`硬件上限与剩余空间`、`假设`、`本轮状态`、`正确性证据`、`完整调用 A/B 结论`、`限制/未测项` 和 `知识更新位置`。明确区分理论峰值、实测可持续上限、实验候选与已晋级默认；没有端到端设备证据时，不声称完整路线加速。
