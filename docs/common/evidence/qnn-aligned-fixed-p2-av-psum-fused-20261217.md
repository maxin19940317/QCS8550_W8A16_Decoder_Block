# QNN P2 长 KV：AV 概率和融合实验

## 问题与方法

`gather()` 在 AV 累加前先单独遍历概率码以计算 `p_total`。候选将该累加融合进已有 AV 遍历，目标是减少一次概率数组读取。实验只改变 `DECODER_BLOCK_FIXED_AV_PSUM_FUSED`，其余 build flags 相同。

- 场景：P2，KV 长度 3968→4096；每个 repetition 包含 128 次单 token RPC。
- 设备：QCS8550 / kalama，transport 1。control/candidate 共享输入；输入身份及设备/主机输入哈希一致，并通过 `artifacts/manifest.sha256` 校验。
- 每个 bundle 丢弃 rep0 warm-up，取 rep1–5。两轮交错次序为 A→B→B→A 与 B→A→A→B；每臂每轮 10 个正式样本，总计每臂 20 个。
- 数值门使用 `summarize.judge_fixed_numeric` 和 [qnn_aligned_acceptance.json](../../../contracts/fixed/qnn_aligned_acceptance.json)，reference 为 manifest 登记的 `qnn-0.3c-formal-d2.tar.gz`，SHA-256 `fd0a17b65d7270a20dff3aff267bcf6405621273bfcb6ab090afd41c123cc712`。

完整 build、build identity、源文件快照、8 个设备 bundle、profile、输入身份和机器可读结果见 [实验归档](../../../artifacts/qnn-evidence/fixed-p2-av-psum-fused-abba-20261217.tar.gz)，SHA-256 `3878e98e7daaf578bee1a6f925fdae95417b7808066d70194e0e0ca771b9b0d7`；该哈希已登记在 [manifest.sha256](../../../artifacts/manifest.sha256)。结构化结果为归档内的 `results.json`。

## 结果

| 统计 | control | AV 融合 candidate | candidate 变化 |
| --- | ---: | ---: | ---: |
| 第 1 轮 ABBA，10 样本 P50 | 894.294843 ms | 906.295072 ms | 慢 1.3419% |
| 第 2 轮 BAAB，10 样本 P50 | 895.965078 ms | 908.270002 ms | 慢 1.3734% |
| pooled，20 样本 P50 | 894.770306 ms | 907.608278 ms | **慢 1.4348%** |
| pooled 范围 | 872.647761–944.317339 ms | 889.771726–930.711560 ms | 重叠 |

两轮都观察到完整调用退化。profile build 每个 128-call repetition 的 P50 ticks：

| 阶段 | control | candidate | 变化 |
| --- | ---: | ---: | ---: |
| PROJECT | 3,998,212 | 3,998,488 | +0.0069% |
| ATTENTION | 6,002,011 | 5,960,941 | -0.6843% |
| AV_WORK | 2,661,932 | 2,520,570 | -5.3105% |
| QK_WORK | 12,727,380 | 12,708,016 | -0.1521% |

AV_WORK 的局部 ticks 减少没有转化为完整调用收益；fixed profile ticks 是嵌套诊断值，不与完整调用 wall time 或 QNN accelerator cycles 等价。

所有 bundle 的 hidden/K/V 跨 arm、跨 repetition 逐字节相同，且每个 repetition 均通过 QNN 数值门：

| 张量 | 最坏 relative L2 | median relative L2 | max abs | 拒绝行 |
| --- | ---: | ---: | ---: | ---: |
| hidden_out | 0.00153943355 | 0.000429485822 | 0.00444739911 | 0 |
| K | 0.0000908273552 | 0.0000528445837 | 0.000960927573 | 0 |
| V | 0.000195677 | 0.0000531942885 | 0.000340761762 | 0 |

唯一输出 SHA-256：hidden `0e8c31e4944ad7acdf66d0a5dac134135c318e33b119da9e854a347252628d21`；K `2d2bd08545691fd4ab21ba3b1abf90769984a85d3ca5860c0518ccf65a1b0e56`；V `c4918c44daf5cab5eb33dfe952d237ddf7c6302c21159e7211899590`。

## 结论

数值正确性通过，但两轮完整调用 P50 均慢约 1.35%，pooled 慢 1.4348%。因此拒绝该性能候选，已从生产源码、构建开关和测试中移除；默认路径不变。AV_WORK 的局部改善不足以抵消端到端退化，不能作为晋级理由。该结果不代表 QNN 性能对齐已完成；后续仍需针对完整调用瓶颈提出并验证其他单变量候选。
