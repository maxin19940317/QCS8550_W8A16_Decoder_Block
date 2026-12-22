# QNN P2 长 KV：fixed QK 四行归约实验

日期：2026-12-16。设备：QCS8550 / SM8550，CDSP，Hexagon v73，transport 1。
比较对象为官方 QNN P2 stateful graph 与仓库 `qnn_aligned_fixed_a16_v1` 的 fixed P2
实现；这不是 dynamic 路线对比，也不是全模型吞吐结论。

## 结论

- fixed-only、显式开关 `DECODER_BLOCK_FIXED_QK_REDUCE4` 的候选在两轮 A→B→A→B P2
  设备采样中，较 fixed control 快 **4.9028%**；所有 3,072 次调用检查通过，control 与
  candidate 的 hidden/K/V 输出逐字节相同。
- 当前官方 QNN 正式 P2 序列的 P50 为 **0.811772 s**。本轮 fixed candidate 的 P50 为
  **1.020874 s**，是 QNN 的 **1.2576 倍**（约慢 **25.76%**）。QNN 与 fixed 序列不是严格
  交错采样，且 clocks 未锁定；此差值为同设备、同 workload、同 power-vote 下的 advisory
  观测，不是最终对齐结论。
- 候选使 fixed profile 的 QK worker ticks 降低约 **17.42%**，但只改善完整调用约 4.9%；
  fixed 仍未与 QNN 性能对齐。该实验开关不提升为默认。

## 证据身份与采集条件

官方 QNN 由 `qnn-net-run` / HTP backend 执行。正式 collector 记录的 QNN SDK 为
`v2.34.0.250424201103_119471`，graph identity SHA-256 为
`2d5fc28467b95a3c5fd0a9d6fe801f5eff512b5b3f7d85546153a2d259889015`，HTP skel SHA-256 为
`68664240ce331750b0841d62afbb21ff8db6ca723b9c23f3dad894078b481c27`。设备 fingerprint 为
`qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`。

fixed control/candidate 使用同一设备、transport 和 manifest 输入：

| 输入 | SHA-256 |
| --- | --- |
| `hidden_long.f32` | `cf69d312dd46cb3e90dd905f07a9bfac824a876498c955ac652f6ed42ad0c688` |
| `fixed_weights.bin` | `3771207016ae778afb2869b1290a0511515f7f034a8107184d7b997d55c8d9af` |
| `fixed_c4096.bin` | `e7e363e6fefc604c342cd20297e9ad0c78743cf8d05b30ab9565932d07de0fff` |
| `fixed_prefix_k.u16` | `1e9319772314928d92d318573076a1ca599e100d4418fdbc9a78acc219c6d1b6` |
| `fixed_prefix_v.u16` | `2fe7329e0cb15bb248a87e61635689243a89d70712a6de47294de4e7e333df17` |

两侧均采用 DCVS off、core/bus MAX corner、40 us sleep latency 和 100 us RPC control
latency；QNN identity 和 fixed 运行记录都注明 clocks 未锁定/未记录。fixed ABBA 采样在
QNN formal collection 开始前约两分钟完成，之后采集 QNN P2 与 fixed profile；这不是
QNN/fixed 逐轮交错实验。全部输入身份与原始结果见
[fixed ABBA/profile 归档](../../../artifacts/qnn-evidence/fixed-p2-qk-reduce4-abba-20261216.tar.gz)、
[官方 QNN P2 归档](../../../artifacts/qnn-evidence/qnn-p2-formal-reduce4-20261216.tar.gz)
及 [manifest.sha256](../../../artifacts/manifest.sha256)。

## 完整调用时长

每个 fixed formal run 为 1 次 warm-up 加 5 次正式 repetition；每个 repetition 包含
KV 3968→4096 的 128 次单 token RPC。两轮 ABBA 的 P50 取 control/candidate 各 10 个正式
repetition 的中位数；范围为这 10 个样本的最小值至最大值。

| 实现 | 正式样本数 | P50 | 最小–最大 |
| --- | ---: | ---: | ---: |
| fixed control | 10 | 1.073505264 s | 1.071459014–1.077284588 s |
| fixed QK reduce4 | 10 | 1.020873777 s | 1.016928544–1.024668219 s |
| 官方 QNN P2 | 5 | 0.811771722 s | 0.807315053–0.820086558 s |

fixed candidate/control 的差值按 `1 - candidate_P50 / control_P50` 计算，为 **4.9028%**。
fixed candidate/QNN 的比值为 `candidate_P50 / QNN_P50 = 1.2576`。QNN collector 的 P2
stateful sequence 通过 K4 byte-consistency 检查，且 `k3d_exceed.tsv` 没有 P2 超限项；
同一 collection 中 P1 的 K3-D 超限记录属于另一场景，不并入 P2 判定。

fixed 四个 ABBA run 共 3,072 次调用。每次的 transport、status、magic、backend、worker
数、KV length 和 `ok` 检查均通过；24 组 formal/warm-up 输出中，hidden、K、V 各自只有
一个 SHA-256，确认 control 与 candidate 输出逐字节相同。

## QK profile 诊断

另对同一 P2 输入分别运行 profile control 与 candidate，各排除 rep0 warm-up，汇总 rep1–5
的 640 次调用。`QK_WORK` 是按仓库 profile 定义累计的 attention worker QTimer ticks；
它是嵌套 worker 诊断值，不是完整调用 wall，也不可与 QNN accelerator cycles 直接换算。

| fixed profile | `QK_WORK` 中位数（5 个正式 repetition 汇总） | 每调用平均 ticks |
| --- | ---: | ---: |
| control | 17,690,363 | 27,641 |
| QK reduce4 | 14,608,713 | 22,826 |

候选的 QK worker ticks 下降 **17.42%**。QNN 对应的单次 c4096 stateful K5 profile 记录
总计 20,536,544 accelerator cycles，其中 QK 为 4,637,765、scaled-QK 为 131,367、
masked-QK 为 2,662,176、AV 为 1,633,311 cycles。这些是 QNN HTP profile 的 accelerator
cycle 归因，不能与 fixed QTimer ticks 或 P2 wall 作数值快慢比较；它们只用于确认 QNN
长 KV 仍有显著 QK/masked-QK/AV 工作。

## 实现与边界

`DECODER_BLOCK_FIXED_QK_REDUCE4` 将四个 QK 行的 HVX dot 结果合并归约，复用
[decoder_hvx_reduce4_words](../../../src/common/linear_hvx.h)；QK 路径和正确的 word byte
extract offsets 位于 [fixed_attention.c](../../../src/fixed/dsp/fixed_attention.c)。
该开关要求 `DECODER_BLOCK_FIXED_QK_UNROLL4`，且只允许 fixed route；默认行为没有改变。

helper simulator、fixed block simulator、fixed service integration、QK quantization
unit test、build-contract 测试、dynamic default build、repository layout、shell syntax
及 `git diff --check` 均通过。Profile builds 的主调用栈和 worker 栈都在预算内。

本轮只证明该 fixed 实验候选对当前 P2 输入保持精确输出并带来 fixed-vs-fixed 性能收益；
它没有复制官方 QNN 的完整执行映射，也没有消除 fixed/QNN 的完整调用差距。后续性能判断
仍需在 clocks 与 workload 条件可比时交错采集 QNN/fixed，并继续针对剩余阶段提出单一、
可证伪的候选。

随后验证的 AV 列和缓存候选未带来可复核的完整调用收益，已回滚；详见
[AV sum cache 负向结果](./qnn-aligned-fixed-p2-av-sum-cache-20261216.md)。
