# 指标口径与跨方案比较

## 不把不同问题压成一个 utilization 数字

至少分清三个问题：

1. **任务级 Busy Rate**：目标推理任务在观察窗口内的执行时间比例。只有得到各硬件活动区间的并集时，才可称硬件活动 busy time；仅测到任务 wall 时应标为 task-level busy rate。
2. **硬件资源活动**：按向量分别报告 `U_Q6`、`U_HVX`、`U_HMX`，并给出事件来源、窗口、分母和频率条件。不要平均或取最大值合成“真实 NPU 利用率”。
3. **Compute Efficiency**：有效工作量/实测时间相对于同数据格式、设备和可持续峰值的比例。没有可验证的工作量、参考峰值和实际频率时，标为不可计算。

若只有单元 active time 和 active interval 的有效频率都有观测，才可按与 [block-optimization](../../block-optimization/SKILL.md) 一致的口径计算 `U_eff = active_time_ratio × active_frequency_ratio`。Q6 busy、HVX MPPS、HTP resource timeline 或某个 graph-node cycle 都不能移作另一个单元的分子/分母。

若用户提出“Q6 很忙而 HVX/HMX 很低，所以其他任务/搬运拉低效率”，把它写成假设。要证明需分别观察 Q6、HVX/HMX active、DMA/AXI、同步等待和同一调用窗口；缺少时只说明可见差异，不归因。

## 常见工具数字的含义

| 数字来源 | 可以回答 | 不能直接推出 |
| --- | --- | --- |
| 完整调用 `host_ns` / wall P50 | 用户可见的某场景调用时长 | 某个硬件单元的 active ratio |
| QNN `Accelerator (execute) time (cycles)` | graph 一次执行的 accelerator-cycle 统计 | host wall、跨 DVFS 条件的绝对时长 |
| QNN HTP Op Instances cycles | graph 内 HTP 子操作的类型/周期归因 | 独立硬件 busy time；不应忽略嵌套/重叠 |
| HTP Resources viewer ratio | 当前 profile viewer 时间窗的 HMX/HVX 资源统计 | SysMon 系统级利用率、跨 capture 稳定常数 |
| SysMon/PMU | 由对应 parser/event 定义的 system-level 活动或计数 | 未确认 event mapping 时的 HTP node 归因 |
| kernel microbenchmark | 指定形状和输入下的局部实现时间 | 完整 decoder block 或全模型吞吐 |

不要直接用 `QNN cycles / 19.2 MHz` 得到 wall，除非确认该 cycle domain、有效频率、DVFS 和计时边界；QTimer 与 accelerator cycles 也不可默认等价。Profile 的子操作时间可能重叠，跨节点或资源的求和需先验证定义。

## A/B 等价性清单

宣布两方案可比前，逐项核对：

- workload：同 block/graph、batch、token 数、KV 长度、mask、位置、stateful/reset、warm-up 和调用边界；
- 输入：hidden、past K/V、weights/constants、context 和数据格式/量化参数；
- 性能定义：完整调用 wall 对完整调用 wall，或同类 per-op cycles 对同类 per-op cycles；不能拿其中一个对另一个；
- 环境：设备/固件/SDK、backend/skel、频率/DCVS、power vote、温度和并发负载；
- 统计：明确 warm-up 排除规则、重复数、执行顺序、median/range 和异常样本处理；
- 运行身份：Dynamic/fixed build identity 与官方 QNN identity 分别存档。

若工作负载相同但 profile 设置、计时 domain 或时钟不同，只能比较映射或提出假设，不能计算快慢比。正式性能结论要归档完整调用输出并按项目验收契约判定。
