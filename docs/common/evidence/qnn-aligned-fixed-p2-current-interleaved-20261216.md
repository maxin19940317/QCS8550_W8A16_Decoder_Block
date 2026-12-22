# QNN 与 fixed 当前 P2 路线交错复测

## 范围与身份

本轮只验证 P2 长 KV decode：KV 3968→4096，每个 formal repetition 为 128 次完整单 token 调用。设备为 QCS8550 / kalama，transport 1。采样次序为 **QNN A1 → fixed B1 → QNN A2 → fixed B2**；每个 run 丢弃 rep0 warm-up，取 rep1–5，共每臂 10 个正式样本。

- 官方 QNN 使用冻结的 P2 stateful graph、QNN SDK `2.34.0.250424` 和 burst 配置。A1/A2 的 runtime、graph、host binary 和 P2 输入身份哈希一致；graph identity SHA-256 为 `2d5fc28467b95a3c5fd0a9d6fe801f5eff512b5b3f7d85546153a2d259889015`。
- fixed 使用不含 profile 插桩的 `qnn_aligned_fixed_a16_v1` 构建，启用 burst、softmax LUT/max-HVX、attention LUT、QK unroll4/reduce4/headpair/prefetch/fast-code、projection fast-code/multiplier cache 和 softmax reciprocal。A1/A2 QNN collection 与固定输入均通过已有契约校验；QNN native KV 与 fixed-layout KV 保留各自哈希，不将不同布局的原始哈希误作字节相同。
- QNN reference 为 manifest 登记的 `qnn-0.3c-formal-d2.tar.gz`，SHA-256 `fd0a17b65d7270a20dff3aff267bcf6405621273bfcb6ab090afd41c123cc712`。A1/A2 的 P2 hidden/K/V 六份输出（含 rep0）均与该 reference 逐字节相同；fixed B1/B2 的输出在两轮间逐字节相同，并按 [fixed 数值门](../../../contracts/fixed/qnn_aligned_acceptance.json)判定。
- 完整 QNN collections、fixed build/source identity、四组原始设备输出、输入哈希、collector snapshots 和结果 JSON 见 [交错复测归档](../../../artifacts/qnn-evidence/fixed-p2-qnn-interleaved-current-20261216.tar.gz)，SHA-256 `5559f00820d394ee3ebf5e25060abfff053bee9a974e599d9a244bb481082ee7`；该哈希登记于 [manifest.sha256](../../../artifacts/manifest.sha256)。

## 完整调用时长

| 轮次 | 官方 QNN P50 | fixed P50 | fixed / QNN | fixed 慢 |
| --- | ---: | ---: | ---: | ---: |
| A1→B1，双方各 5 个样本 | 811.266765 ms | 899.209897 ms | 1.1084× | 10.8402% |
| A2→B2，双方各 5 个样本 | 814.279482 ms | 892.061550 ms | 1.0955× | 9.5523% |
| pooled，双方各 10 个样本 | 812.989524 ms | 896.210548 ms | 1.1024× | **10.2364%** |
| pooled 最小–最大 | 802.352240–819.532918 ms | 882.640101–920.603493 ms | 不重叠 | — |

两轮方向一致，且 pooled 样本范围不重叠；但两侧 HTP clocks 均未锁定/记录，交错采样只能降低时间漂移风险，不能据此作频率归一化的资格结论。性能仍为 **ADVISORY**，不能宣称已完成 QNN 性能对齐。

## 数值与设备执行结果

新采集的 QNN P2 K4 检查通过、K3-D 超限行为数为 0。fixed B1/B2 所有 repetition 均通过 fixed→QNN 数值门，拒绝行均为 0：

| 张量 | 最坏 relative L2 | median relative L2 | max abs | 拒绝行 |
| --- | ---: | ---: | ---: | ---: |
| hidden_out | 0.00153943355 | 0.000429485822 | 0.00444739911 | 0 |
| K | 0.0000908273552 | 0.0000528445837 | 0.000960927573 | 0 |
| V | 0.000195677 | 0.0000531942885 | 0.000340761762 | 0 |

fixed 唯一输出 SHA-256：hidden `0e8c31e4944ad7acdf66d0a5dac134135c318e33b119da9e854a347252628d21`；K `2d2bd08545691fd4ab21ba3b1abf90769984a85d3ca5860c0518ccf65a1b0e56`；V `c4918c44daf5cab5eb33dfe952d237ddf7c6302c21159e7211899590`。QNN 两轮唯一输出 SHA-256：hidden `bf5a772552b771884bdc3cbbf0dd5f8510b31b6730eefdb2eb12e565c9e50220`；K `6f979d9bf0da572343ca9b330fbe8e5c8b3bc22a23c82b39071a9b3d4f17cd5b`；V `1a1f2ed6c424d61b24652878df93bff4f705b6e5b70adb448fe363f38221adb4`。

QNN formal collection 另确认四个 K5 case 中七个投影的 HMX 检查通过。P1 sequence 仍有 9 个位置触发 K3-D 数值拒绝，属于不同场景，不并入本轮 P2 结论。

## 结论与后续

当前显式 fixed 优化组合的 P2 数值结果合格；交错采样后完整调用 P50 仍比官方 QNN 慢 **10.2364%**。这比旧的 1.3252× 观测更接近，但计时插桩、采样批次与硬件频率条件均不同，不能把数值变化单独归因于某个优化。AV probability-sum 融合候选也已因完整调用退化而回退，详见 [AV 融合负结果](./qnn-aligned-fixed-p2-av-psum-fused-20261217.md)。

因此目前只更新 P2 的数值/性能观察，不晋级默认，不宣称整体复刻完成。下一轮应继续从 fixed attention 中可被单独验证的完整调用成本提出候选，并保持数值门、跨轮输出字节一致和 QNN/fixed 交错采样。
