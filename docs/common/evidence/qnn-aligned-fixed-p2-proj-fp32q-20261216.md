# QNN P2 长 KV：投影 FP32 重定标实验

## 问题与假设

在 fixed P2 已启用逐输出通道 multiplier cache 的基础上，尝试将投影输出重定标从 FP64 改为 FP32，以减少每输出通道的浮点成本。候选仅由 `DECODER_BLOCK_FIXED_PROJ_FP32_QUANT` 显式启用，并要求 projection fast-code 与 multiplier-cache；默认实现不变。

假设是投影量化的 FP32 快路径能降低完整调用时间，同时保持 fixed→QNN 数值契约。候选保留原 FP64 倍率供边界回退。

## 身份与方法

- 场景：P2，KV 长度 3968→4096；每个 repetition 为 128 次单 token RPC。
- 设备：QCS8550 / kalama，transport 1。control 与 candidate 使用同一设备和 manifest-bound 输入；完整 build identity、设备环境及原始输出包含在归档中。
- 每个 formal run 丢弃 rep0 warm-up，统计 rep1–5。两轮交错次序分别为 A→B→B→A 与 B→A→A→B；每臂每轮 10 个正式样本，合计每臂 20 个。
- control 与 candidate 均为 profile build；HTP clocks 未锁定。因此 wall-time A/B 是本次设备条件下的观测，不是频率归一化结论。
- 数值判定复用 `summarize.judge_fixed_numeric` 与 [qnn_aligned_acceptance.json](../../../contracts/fixed/qnn_aligned_acceptance.json)，QNN reference 为 manifest 注册的 `qnn-0.3c-formal-d2.tar.gz`（SHA-256 `fd0a17b65d7270a20dff3aff267bcf6405621273bfcb6ab090afd41c123cc712`）。
- P2 workload 的五个官方 QNN formal sequence P50 为 **811.771722 ms**，由 [qnn-p2-formal-reduce4-20261216.tar.gz](../../../artifacts/qnn-evidence/qnn-p2-formal-reduce4-20261216.tar.gz) 中 `timing_sequences.tsv` 复算。它与本轮 fixed profile runs 并非同步采集，跨实现比较仅作参考。

## 结果

| 统计 | control：cache + FP64 | candidate：cache + FP32 | candidate 改善 |
| --- | ---: | ---: | ---: |
| 第 1 轮 ABBA，10 样本 P50 | 897.447165 ms | 897.807344 ms | -0.0401% |
| 第 2 轮 BAAB，10 样本 P50 | 895.731350 ms | 889.642680 ms | +0.6797% |
| pooled，20 样本 P50 | 896.055183 ms | 891.445704 ms | +0.5144% |
| pooled 范围 | 876.270009–937.512653 ms | 848.805368–933.805765 ms | 重叠 |

相对独立采集的官方 QNN P2 P50，control 慢 **10.3827%**，candidate 慢 **9.8148%**；该跨批次比例受未锁时钟与采样条件限制。

profile 中每 128-call repetition 的 P50 tick 汇总如下。它们用于定位本候选影响，不与 QNN accelerator cycles 换算：

| 阶段 | control | candidate | 变化 |
| --- | ---: | ---: | ---: |
| PROJECT | 3,997,947 | 3,970,970 | -0.6748% |
| ATTENTION | 6,000,030 | 5,994,548 | -0.0914% |
| QK_WORK | 12,728,392 | 12,736,454 | +0.0633% |
| AV_WORK | 2,662,206 | 2,656,118 | -0.2287% |

### 数值门

8 个 formal run 的 hidden/K/V 六个 repetition 均在 repetition 间逐字节一致；输入哈希均匹配 manifest。control 与 candidate 对 QNN 的 128 行输出比较都零拒绝行：

| 张量 | candidate 最坏 relative L2 | median relative L2 | max abs | 门线 |
| --- | ---: | ---: | ---: | --- |
| hidden_out | 0.00117688293 | 0.000429485822 | 0.00444739911 | 0.01 / 0.001 / 0.03 |
| K | 0.0000908273552 | 0.0000528445837 | 0.000960927573 | 0.0005 / 0.002 |
| V | 0.000195677 | 0.0000531942885 | 0.000340761762 | 0.0005 / 0.002 |

K/V 与 control 逐码相同；hidden_out 有变化但仍满足当前 QNN contract。精度通过不代表性能晋级。

## 结论与后续

该候选的 pooled 完整调用收益仅 **0.5144%**，第一轮略慢、第二轮小幅改善，且 profile 中 PROJECT 只下降 **0.6748%**。收益不稳定且不足以支持额外 FP32 cache 状态与代码路径，因此不保留为生产候选； multiplier cache 保持独立、显式的原有路径。QNN 性能对齐仍未完成。

此轮所有 build、source snapshot、8 组 raw device outputs、profile、输入身份和数值比较摘要均在 [实验归档](../../../artifacts/qnn-evidence/fixed-p2-proj-fp32q-abba-20261216.tar.gz) 中；SHA-256 为 `b6ab1a2b4d240be78133dd6b813f8d69e4c184447987f9f0091f370079e16354`，已登记于 [manifest.sha256](../../../artifacts/manifest.sha256)。
