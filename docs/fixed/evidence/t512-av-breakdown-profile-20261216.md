# Fixed T512 AV 与输入路径分项 profile

## 目标与状态

路线为 `qnn_aligned_fixed_a16_v1`，场景为空 KV 的 T512 prefill。目标是将 AV 的打包、
HMX、读回和重定标分开，并拆出输入 finite-value 检查、FP32→U16 编码及两次残差。

状态：`诊断通过`。本轮只有 profile 插桩与归因采样；没有接入 AV 优化候选，也没有无
profile 完整调用 A/B，不能据此声称性能提升。

## 身份与采集

- 设备：QCS8550 / kalama，transport 1，fingerprint
  `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`。设备序列号仅记录 SHA-256：
  `8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
- 构建路线：`qnn_aligned_fixed_a16_v1`，profile build；源码快照以
  `build-identity.txt` 内逐文件 SHA-256 为准，文件 SHA-256 为
  `ac7d99f67e64d864a223808fdb900580907b0785e321307804c8a198aa9174ea`。
  使用 T512、AV prefix、projection precompute/integer/cached、parallel rows、QK integer/block
  LUT、SwiGLU integer、RoPE map/integer 和 FFN group 4 等显式 fixed 开关。
- 输入均与 `artifacts/manifest.sha256` 匹配：`fixed_weights.bin`
  `3771207016ae778afb2869b1290a0511515f7f034a8107184d7b997d55c8d9af`；
  `fixed_t512.bin` `b62aad82ac2179294170ccc34857b23219208c9a308cfb036328ab95c79f3d24`；
  `hidden_short.f32` `500863dcc054381cf6a59ba56b7adc6210fb38b223b79ccdea5d6488f763724c`；
  `hidden_next.f32` `59127fb893bf66db7e2de997426c8a692a3645a00c8904b5056e72fc985c5d41`。
- 使用 profile formal runner，rep0 作预热，统计 rep1–5。分段计时为 19.2 MHz QTimer，
  毫秒按 `ticks / 19,200` 换算。设备时钟未锁定，未采集 HMX/HVX active-time 或同窗频率；
  结果为 ADVISORY。
- 原始记录包含 profile/steps TSV、build identity、输入哈希、设备与 transport 信息及运行命令；
  外部归档 SHA-256 为 `7d6aeac468c6e4b30d12654df1e97cf66e05c18e00d46ebb827f5c0027854142`，
  路径和索引见 [性能基线](../../performance-baseline.md)。

## 结果

profile 子段均为嵌套诊断值。T512 profile 入口各阶段的 P50 和五样本范围：

| 阶段 | P50 (ms) | 范围 (ms) |
| --- | ---: | ---: |
| PREP | 258.653 | 256.524–260.687 |
| PROJECT | 483.928 | 464.132–497.111 |
| BIAS_ROPE | 272.984 | 259.737–284.486 |
| KV_CONVERT | 2.696 | 2.682–2.700 |
| ATTENTION | 94.109 | 93.502–95.507 |
| MIDDLE | 446.834 | 438.334–447.278 |
| SWIGLU | 289.091 | 285.292–291.145 |
| COMMIT | 12.653 | 12.049–12.906 |

`AV_WORK` 与其子段：

| 子段 | P50 (ms) | 范围 (ms) |
| --- | ---: | ---: |
| AV_WORK（外层） | 382.500 | 379.298–385.268 |
| AV_PACK_WORK | 75.256 | 73.338–75.510 |
| AV_HMX_WORK（accumulator clear + MM API） | 0.276 | 0.275–0.280 |
| AV_READBACK_WORK（读回及其等待） | 0.435 | 0.430–0.439 |
| AV_REQUANT_WORK | 304.649 | 303.597–307.606 |

每个 repetition 先求 AV 子段和，再对五个和取中位数为 **380.873 ms**；它不等于分别
对四列取 P50 后相加，也不应与 `AV_WORK` 外层重复累计。该 profile 将主要归因指向读回后
重定标，而不是 HMX MM API 时间。

`MIDDLE` 的输入检查与残差子段：

| 子段 | P50 (ms) | 范围 (ms) |
| --- | ---: | ---: |
| INPUT_CHECK | 113.012 | 106.287–113.157 |
| INPUT_ENCODE | 202.670 | 201.613–203.391 |
| RESIDUAL1_WORK | 63.377 | 62.834–64.371 |
| RESIDUAL2_WORK | 67.623 | 66.292–68.597 |

四个子段按每个 repetition 求和后的 P50 为 **446.703 ms**；`MIDDLE` 外层 P50 为
446.834 ms。`INPUT_CHECK` 包含入口 finite scan 及编码函数内部检查。T512 外层八个计时槽
每 repetition 求和后的 P50 为 1852.446 ms，未覆盖完整 Host wall；profile runner 的 T512
Host wall P50 为 2470.108 ms（范围 2461.392–2509.771 ms）。两者边界不同，不将阶段和当作
完整调用时长，也不与无 profile 基线拼接。

新 profile run 的六组 prefill hidden/K/V 输出与既有 QK block-LUT profile run 逐字节相同。
该核对只验证本次插桩未改变这组输入上的输出；正式 fixed 数值验收仍需按对应契约与归档执行。

## 判读与下一步

当前能观测到 AV 的重定标 P50 约 304.649 ms，打包约 75.256 ms；HMX API 与读回阶段明显较短。
硬件持续 HMX/HVX 吞吐、DDR 带宽、资源 active-time 和有效频率本轮均未测，不能据此计算硬件
利用率或性能下界。

下一项候选应是显式 fixed-T512 AV 路径：复用 QK 已验证的批量合并与精确块查表，对查表域外
以及 INT32 批量合并范围外保留原 INT64/浮点精确路径。AV 可见归约最长 512 项，必须先给出
累加范围证明及回退边界测试，再用真实 HMX 比较全部 458,752 个 AV 码，最后做同输入交错的
无 profile 整块 A/B。以上门槛尚未执行。
