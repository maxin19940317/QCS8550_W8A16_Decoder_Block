# fixed P2 AV head-pair gather 候选复测

## 范围与身份

本轮只验证 fixed P2 长 KV decode：KV 3968→4096；每个 formal repetition 为 128 次完整单 token 调用，丢弃 rep0 warm-up，统计 rep1–5。设备 transport 为 1，设备标识为 QCS8550 / kalama，Android `13/TKQ1.231222.001/328`。

- 交错顺序：R1 为 **A1(control) → B1(candidate) → B2(candidate) → A2(control)**；R2 为 **B3(candidate) → A3(control) → A4(control) → B4(candidate)**。每个 run 有 5 个 formal 样本，共 20 个样本/臂。
- 两臂均基于 source commit `9bfd71c9073678c23c8b47422ffba3dbc7bec99f` 与同一 fixed performance profile；candidate 只增加显式 `DECODER_BLOCK_FIXED_AV_HEADPAIR`，control 不启用。host/skel SHA-256：control `f563c56f…f088d97` / `79b9b964…280bde5`，candidate `368e2697…087727a` / `0e0259b7…7468fad`。完整 build identity 与源文件快照在归档中。
- 两臂输入的 weights、hidden、C4096、prefix K/V 哈希一致；QNN reference archive 为 manifest 登记的 `qnn-0.3c-formal-d2.tar.gz`，SHA-256 `fd0a17b65d7270a20dff3aff267bcf6405621273bfcb6ab090afd41c123cc712`。
- 原始设备输出、运行环境、输入哈希、build/source identity 和测试源码见 [实验归档](../../../artifacts/qnn-evidence/fixed-p2-av-headpair-abba-20261216.tar.gz)，SHA-256 `289d27ac2cbace15fbdde9e75258a61cd39184b9b3bae74d5bb70d49a8563953`；已登记于 [manifest.sha256](../../../artifacts/manifest.sha256)。

## 完整调用时长

| run | arm | P50 (ms) | min–max (ms) |
| --- | --- | ---: | ---: |
| A1 | control | 891.519787 | 883.399784–918.679484 |
| B1 | candidate | 893.834947 | 876.015724–921.360518 |
| B2 | candidate | 882.529482 | 878.605360–901.057711 |
| A2 | control | 889.118280 | 886.097546–895.030522 |
| B3 | candidate | 886.770414 | 878.524739–913.239899 |
| A3 | control | 889.431773 | 855.903961–910.949374 |
| A4 | control | 889.968752 | 888.726621–912.264118 |
| B4 | candidate | 881.690107 | 870.106880–921.303954 |
| pooled | control / candidate | 889.700262 / 883.037083 | control 855.903961–918.679484; candidate 870.106880–921.360518 |

Pooled P50 表面上 candidate 快 **0.7489%**，但 20 个逐 repetition 配对样本中 candidate 仅 **10/20** 更快；配对差值中位数为 candidate 相对 control **快 0.0187%**，即没有可重复的性能信号。两个臂的观测范围明显重叠。采集环境没有记录 HTP/DSP frequency，因此不作频率归一化或 QNN/fixed 性能差距结论。

## 数值与结论

8 个 run 的 144/144 个“repetition × tensor”数值门检查通过；control/candidate 及各 repetition 的 hidden、K、V 输出逐字节相同。各臂唯一输出 SHA-256：hidden `0e8c31e4944ad7acdf66d0a5dac134135c318e33b119da9e854a347252628d21`；K `2d2bd08545691fd4ab21ba3b1abf90769984a85d3ca5860c0518ccf65a1b0e56`；V `c4918c44daf5cab5eb33dfe952d23798824587ddf7c6302c21159e7211899590`。最坏 QNN 数值门指标与 P2 baseline 相同：hidden relative L2 `0.00153943355` / max abs `0.00444739911`；K `0.0000908273552` / `0.000960927573`；V `0.000195677` / `0.000340761762`。

**结论：拒绝 AV head-pair gather 候选，不晋级默认，也不再增加重复轮次。** 该候选的 paired AV gather 及实验开关已从工作源码撤回；配对实验只支持 fixed-vs-fixed 的 advisory 结论，不更新官方 QNN 对齐结果。现有 QNN/fixed P2 完整调用差距仍以[当前交错复测报告](./qnn-aligned-fixed-p2-current-interleaved-20261216.md)为准。后续 RoPE 子阶段计时见[fixed P2 RoPE profile](./qnn-aligned-fixed-p2-rope-op-profile-20261216.md)。
