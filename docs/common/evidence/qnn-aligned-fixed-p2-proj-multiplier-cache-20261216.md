# QNN P2 长 KV：投影倍率缓存复测

## 问题与假设

Hexagon 反汇编显示 fixed projection 的逐输出通道缩放路径会调用 FP64 division helper。已有显式候选在 block 创建时按 FIRST/STATEFUL graph 与 projection 预计算倍率，运行时重用；乘法/除法表达式顺序及投影输出码保持不变。

早期 cache ABBA 的一个 source hash 与当时工作树不一致，不能直接作为当前源码的性能结论。本报告使用当前同一源码重新构建 cache-off/cache-on，并重新完成设备采样。

## 身份与方法

- 场景：P2，KV 长度 3968→4096；每个 repetition 是 128 次单 token RPC。
- 设备：QCS8550 / kalama，transport 1。两臂使用相同 build switches，candidate 仅增加 `DECODER_BLOCK_FIXED_PROJ_MULTIPLIER_CACHE`；build identity、source hashes、host/skel pair、profile、设备环境和 raw output 都在归档中。
- 每次 formal run 丢弃 rep0 warm-up，统计 rep1–5。两轮交错顺序为 A→B→B→A 与 B→A→A→B；每臂每轮 10 个正式样本，合计每臂 20 个。
- 输入均符合 manifest：`hidden_long.f32` `cf69d312…ad0c688`；`fixed_weights.bin` `37712070…c8d9af`；`fixed_c4096.bin` `e7e363e6…de0fff`；prefix K `1e931977…c6d1b6`；prefix V `2fe7329e…e333df17`。
- 数值判定复用 `summarize.judge_fixed_numeric` 和 [qnn_aligned_acceptance.json](../../../contracts/fixed/qnn_aligned_acceptance.json)，reference 是 manifest 注册的 `qnn-0.3c-formal-d2.tar.gz`，SHA-256 `fd0a17b65d7270a20dff3aff267bcf6405621273bfcb6ab090afd41c123cc712`。
- 官方 QNN P2 五个 sequence 的 P50 为 **811.771722 ms**，由 [qnn-p2-formal-reduce4-20261216.tar.gz](../../../artifacts/qnn-evidence/qnn-p2-formal-reduce4-20261216.tar.gz) 的 `timing_sequences.tsv` 复算。QNN 与 fixed 不是本轮同步交错运行，且 HTP clocks 未锁；跨实现差值只作参考。

## 结果

| 统计 | cache-off control | multiplier-cache candidate | candidate 改善 |
| --- | ---: | ---: | ---: |
| 第 1 轮 ABBA，10 样本 P50 | 930.587004 ms | 907.373985 ms | 2.4944% |
| 第 2 轮 BAAB，10 样本 P50 | 929.168154 ms | 912.485992 ms | 1.7954% |
| pooled，20 样本 P50 | 929.962890 ms | 911.997552 ms | 1.9318% |
| pooled 范围 | 907.871349–975.785051 ms | 867.162451–953.825987 ms | 重叠 |

相对独立采集的官方 QNN P2，当前 candidate 慢 **12.3466%**（1.1235×）；这不是锁频或同批次比较，不能用作正式归一化性能资格结论。

control 与 candidate 的 hidden/K/V 在所有 8 个 formal run、rep0–5 中逐字节相同，唯一 SHA-256 分别为 hidden `0e8c31e4944ad7acdf66d0a5dac134135c318e33b119da9e854a347252628d21`、K `2d2bd08545691fd4ab21ba3b1abf90769984a85d3ca5860c0518ccf65a1b0e56`、V `c4918c44daf5cab5eb33dfe952d23798824587ddf7c6302c21159e7211899590`。对 QNN reference 的每个 repetition 均零拒绝行：

| 张量 | 最坏 relative L2 | median relative L2 | max abs |
| --- | ---: | ---: | ---: |
| hidden_out | 0.00153943355 | 0.000429485822 | 0.00444739911 |
| K | 0.0000908273552 | 0.0000528445837 | 0.000960927573 |
| V | 0.000195677 | 0.0000531942885 | 0.000340761762 |

profile build 每个 128-call repetition 的 P50 ticks：

| 阶段 | control | candidate | 变化 |
| --- | ---: | ---: | ---: |
| PROJECT | 4,641,442 | 3,996,895 | -13.8868% |
| ATTENTION | 6,003,372 | 6,001,414 | -0.0326% |
| QK_WORK | 12,731,295 | 12,729,402 | -0.0149% |
| AV_WORK | 2,678,273 | 2,661,898 | -0.6114% |

PROJECT 的局部节省显著大于完整调用收益；其它阶段基本不变。worker ticks 是 fixed profile 的嵌套诊断值，不与 QNN accelerator cycles 换算。

## 结论与后续

当前源码下，multiplier cache 在两轮中均降低 P2 完整调用 P50，pooled 改善 **1.9318%**；输出逐字节不变，QNN 数值门通过。该显式 fixed-only 候选保留，但收益不足以宣称已复刻 QNN 性能，也不晋升默认。P2 fixed/QNN 差距仍待在可比时钟和同批次条件下进一步缩小与验证。

完整 control/candidate build、source snapshot、8 组 raw device outputs、profile、输入身份和数值摘要见 [ABBA 归档](../../../artifacts/qnn-evidence/fixed-p2-proj-multiplier-cache-abba-20261216-v2.tar.gz)，SHA-256 `3b3fcc2c97eb777eedb6089b353e88c67008310f5dff34dff115b19bef52b6da`，已登记于 [manifest.sha256](../../../artifacts/manifest.sha256)。
