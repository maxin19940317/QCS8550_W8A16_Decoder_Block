# 当前性能证据

## 资格

下列数据来自 QCS8550 真机、默认电源行为和未锁定时钟，因此均为
**ADVISORY**。它们用于定位和规划，不代表完整模型 token 吞吐。验收契约
`contracts/dynamic/acceptance.md` 以提交 `ee5770b` 的 formal 结果为回退基线（上限为基线的
1.10 倍），这不改变数据本身的 ADVISORY 资格。源码来源与报告哈希见
`artifacts/source-files.sha256`。

## 晋级前 HVX 默认路线的 formal 结果

| 默认组合 | 短 KV 0→512 | 长 KV 3968→4096 | T512 prefill |
| --- | ---: | ---: | ---: |
| 单线程 attention（`46c7905`） | 3917.527 ms | 2479.453 ms | 1847.570 ms |
| attention 分给四个 worker（`ee5770b`） | 3646.808 ms | 1461.296 ms | 1596.163 ms |
| 当前布局正式复验（`6cc1386`） | 3540.945 ms | 1029.766 ms | 1123.261 ms |

每项为 1 次预热加 5 次采样的 wall p50。前两组的输出和 K/V 逐字节一致；当前布局
复验的三场景精度通过，K/V 与当前 CPU 参考逐字节一致。明细见
`docs/common/evidence/migration-report.md`。验收回退上限仍以 `ee5770b` 为基线，本次结果
不用于放宽或重定基线。

这些归档的后端号为 1，是 HMX 晋级前的历史证据；当前验收要求动态默认后端号为 2，
因此旧归档不代表当前默认执行件已完成 formal。

## HMX 晋级依据

默认 HMX 投影在 TURBO 投档下完成过同轮 HVX/HMX 对照。三轮中同一轮的 HMX 块 8
相对 HVX：short 快 17.4% 到 21.9%，long 快 14.9% 到 21.8%，prefill 快 43.7% 到
46.4%；62 个输出与 K/V 文件逐字节一致。另一次按默认 HMX 配置采集的 formal 协议
观测为 short 2142.1 ms、long 892.3 ms、prefill 621.5 ms。

这些结果均未登记为当前提交的 `evidence/` 归档，资格仍为 **ADVISORY**，只作为晋级
实现的依据，不替代新的 formal 验收。完整条件、复测和未测项见
`docs/dynamic/evidence/hmx-projection-probe.md`。

## 晋级前 HVX 路线的固定点归因

已晋级的 HVX attention、四 worker HVX 投影和 8 行 prefill 组合，在同一 profile
构建下得到以下 Host wall 中位数。每点预热一次、正式五次，输入文件准备不在
计时区间内。

| 固定点 | Host wall p50 |
| --- | ---: |
| T1，L=0 | 6.318 ms |
| T1，L=256 | 7.045 ms |
| T1，L=3968 | 19.040 ms |
| T128，空 KV | 527.139 ms |
| T512，空 KV | 2372.891 ms |

该归因早于 prefill FFN 中段四 worker 的最终晋级。最终晋级记录给出的 T512
正式复验 wall p50 为 **1877.545 ms**；可用来源报告没有列出同一最终二进制
的完整五点表，因此不对缺失点做推算。

## 完整三场景晋级记录

| 实现状态 | 短 KV 0→512 | 长 KV 3968→4096 | T512 prefill |
| --- | ---: | ---: | ---: |
| HVX attention 与预取，单 worker | 6933.173 ms | 3238.729 ms | 6338.841 ms |
| 加入四 worker 投影 | 3925.788 ms | 2495.506 ms | 3281.246 ms |
| 加入 8 行 prefill | 3917.780 ms | 2501.019 ms | 2369.850 ms |
| 再加入 prefill FFN 四 worker | 未在可用报告中列值 | 未在可用报告中列值 | 1877.545 ms |

每项为完整序列或整片 wall p50，三场景均使用一次预热和五次正式重复。不同
行来自连续晋级记录，不应横向相减为严格加速比。

## 数值结果

各正式晋级记录均对独立 CPU 参考核对三场景，28690 行记录中相对 L2 超过
0.05 的行数为 0，最大相对 L2 为 `6.23885e-05`。K/V 与基线逐字节一致，
T512 后续 decode 把有效长度推进到 513。以上为历史记录。

## 单线程 attention 组合的分段归因

本节测于 attention 并行化之前。并行时 profile 构建把 QK、softmax、AV 合计记在 QK 段。
当前 HMX 默认组合的 T512 分段见 [同输入 QNN 对照](dynamic/evidence/t512-qnn-comparison.md)。

2026-12-07，提交 `2699412` 的 profile 构建，在验收契约指定的 kalama 设备上采集
（序列号哈希和 fingerprint 已核对）。每点预热一次、记录五次，取 p50；DSP 分段为
独占 qtimer 计时（19.2 MHz），百分比相对该点的 Host wall。时钟未锁定
（`walt`），`cpu-0-0` 温度运行前 38.0°C、运行后 39.2°C，数据为 **ADVISORY**。
各固定点输出与 CPU 参考的最大相对 L2 为 `6.23885e-05`；本次未核对 K/V。

| 分段（ms） | T1 L=0 | T1 L=256 | T1 L=3968 | T128 | T512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Host wall p50 | 6.199 | 6.976 | 18.990 | 395.372 | 1851.128 |
| q/k/v 投影 | 0.742 (12.0%) | 0.738 (10.6%) | 0.743 (3.9%) | 37.056 (9.4%) | 148.141 (8.0%) |
| QK | 0.007 (0.1%) | 0.378 (5.4%) | 5.724 (30.1%) | 12.274 (3.1%) | 188.836 (10.2%) |
| softmax | 0.003 (0.1%) | 0.285 (4.1%) | 4.531 (23.9%) | 9.379 (2.4%) | 148.343 (8.0%) |
| AV | 0.022 (0.4%) | 0.084 (1.2%) | 2.140 (11.3%) | 4.183 (1.1%) | 36.361 (2.0%) |
| o 投影 | 0.727 (11.7%) | 0.722 (10.3%) | 0.727 (3.8%) | 44.352 (11.2%) | 177.676 (9.6%) |
| gate/up 投影 | 1.751 (28.3%) | 1.748 (25.1%) | 1.756 (9.2%) | 128.170 (32.4%) | 513.136 (27.7%) |
| SwiGLU 与 down 输入量化 | 1.308 (21.1%) | 1.320 (18.9%) | 1.310 (6.9%) | 48.839 (12.4%) | 194.914 (10.5%) |
| down 投影 | 0.542 (8.7%) | 0.548 (7.9%) | 0.539 (2.8%) | 52.600 (13.3%) | 211.618 (11.4%) |
| 其余 DSP 段 | 0.460 (7.4%) | 0.458 (6.6%) | 0.459 (2.4%) | 54.913 (13.9%) | 220.897 (11.9%) |

“其余 DSP 段”为 q/k/v 前处理、bias 与 RoPE、FFN 前处理和提交。各段 p50 相互独立，
相加不严格等于 wall，差额还包含 RPC 与 Host 开销。

原始记录归档为仓库外的
`/home/maxin/Code/QNN/QCS8550_evidence/2699412-profile.tar.gz`，SHA-256
`b1099b79dfa2273f85bec4a7e72241bb8a5abb0d5986e697fbe6b9e8852abc32`，登记在
`artifacts/manifest.sha256`。它是归因记录，不经过验收判定，`tools/common/evidence.py verify`
不适用。

## 当前瓶颈

历史 HVX 路线的分段结果如下：

- 长上下文 decode（L=3968）的 QK、softmax、AV 三段合计约占 wall 65.3%，是并行化
  attention 的依据；
- 短上下文 decode（L=0）以 gate/up 投影（28.3%）与 SwiGLU 加 down 输入量化
  （21.1%）最大，这两段此后未改动；
- T512 prefill 以 gate/up 投影最大（27.7%）。

长时间降频、功耗和并发负载未测。

## Fixed T512 AV 与输入子段 profile

2026-12-16 在 QCS8550 / kalama、transport 1 上，以 fixed T512 profile build 对空 KV prefill
预热一次并测五次。19.2 MHz QTimer 分段显示 `AV_WORK` P50 为 382.500 ms，其中按样本先求和
再取中位数的 AV 子段为 380.873 ms：pack 75.256 ms、HMX clear/MM API 0.276 ms、readback
0.435 ms、requant 304.649 ms。输入检查、编码和两次残差子段的样本和 P50 为 446.703 ms。
这些是 profile 归因值，不是无 profile 性能 A/B；设备未锁频，均为 ADVISORY。采集身份、
输入哈希、分项范围和未测项见 [Fixed T512 profile 报告](fixed/evidence/t512-av-breakdown-profile-20261216.md)。

原始 profile TSV 与构建/设备身份归档于仓库外：
`/home/maxin/.copilot/session-state/89e6f48e-41a9-4df0-bcd5-1d670d305235/files/fixed-t512-av-breakdown-profile-r2-20261216.tar.gz`，
SHA-256 `7d6aeac468c6e4b30d12654df1e97cf66e05c18e00d46ebb827f5c0027854142`。

## Fixed T512 SoA HVX 投影 profile

2026-12-18 的 fixed T512 实验候选单独 profile 中，rep1–5 的投影重定标字段
`ROPE_WORK` p50 为 67.553 ms，RMS 的 `PREP` 为 262.819 ms，RoPE 的
`BIAS_ROPE` 为 288.012 ms。字段含嵌套，独立中位数不能相加；非正式、
未锁频，不能取代无 profile 的完整调用对照。身份、正确性与 ABBA 结果见
[SoA HVX 报告](fixed/evidence/t512-soa-hvx-projection-abba-20261218.md)。

原始 profile TSV、完整设备输出与构建/设备身份归档于仓库外：
`/home/maxin/Code/QNN/QCS8550_evidence/t512-soa-hvx-profile-20261218.tar.gz`，
SHA-256 `43c60d1ea843c85cdf326c13fcd443621d95e20c99e93ee65796c3d10c5315fc`。
其中 `run/prefill/raw/profile.tsv` SHA-256 为
`fd0a72fac68e331fda43cca10962d9d2a344bc9382f1ea3a2c2b736b20ee606d`。

## Fixed T512 内存与 AXI 观测

2026-12-17 对 fixed T512 实验候选采集 SysMon CDSP AXI；第二轮每次调用的
采样覆盖率为 97.99%–99.50%，不把缺失区间外推为完整调用流量。数据为
ADVISORY，分阶段逻辑字节数和 QNN counter 的口径差异见
[内存观测报告](fixed/evidence/t512-memory-observation-20261217.md)。
两轮原始 SysMon 及 parser 输出保存在仓库外
`/home/maxin/Code/QNN/QCS8550_evidence/fixed-t512-memory-sysmon-20261217.tar.gz`，
SHA-256 `6346eab94967556ba1a26ef9d570c2abf3eabebf2d4aac0dcf35f4bbf55c8c86`。

后续显式 AV block-LUT 候选已在真实 HMX 上逐码通过，并完成无 profile 整块 ABBA：
control pooled P50 为 2515.283 ms，candidate 为 2323.338 ms（快 7.631%）。这只是 fixed T512
性能候选，设备未锁频、无 Q6/HMX active-time 计数，不改默认基线。输入、build identity、样本、
输出字节和归档 SHA-256 见 [AV block-LUT ABBA 报告](fixed/evidence/t512-av-block-lut-abba-20261217.md)。

2026-12-17 按 AV prefix、block-LUT、panel 与输入 HVX/并行开关重采 profile，rep1–5 的
AV_WORK P50 为 149.920 ms；AV 子段逐样本先求和后的 P50 为 148.434 ms，其中 pack 11.276 ms、
HMX API 与 accumulator readback API 合计 0.680 ms、重定标 136.478 ms。完整 profile-call
P50 为 2022.478 ms，不能与无 profile 的 2.010 秒候选 wall 混作同一数据。

另以真实 HMX 逐码探针测 API 边界，458,752 个 AV 码两 worker 配置均与 fixture 完全一致；
该 probe 不含 AV panel 且请求 turbo，其计时仅作诊断，不与整块 profile 直接比较。当前证据将
下一优化优先级指向 AV 重定标，而不是 HMX issue/readback 搬运；尚无 HMX active-time、
有效频率或同步 DDR 带宽计数。分段边界、API 计时限制及逐码结果见
[AV 同步与读回报告](fixed/evidence/t512-av-sync-readback-20261218.md)。原始数据包 SHA-256
`0002f83b413529e5ee27defaab36618434de98b1c8fbb714961e85caebd348e1`，已登记于
`artifacts/manifest.sha256`。

fixed T512 实验组合的 QK、score、softmax 和 AV 已增加显式诊断构建，并完成
逐 tile QTimer、选定逻辑搬运计数和同窗 SysMon 采样；这是插桩结果，不更新默认
性能基线。范围与限制见 [阶段内存观测](fixed/evidence/t512-memory-stage-capture-20261217.md)。
原始 SysMon 归档位于
`/home/maxin/Code/QNN/QCS8550_evidence/fixed-t512-memory-stages-sysmon-20261217.tar.gz`，
SHA-256 `39596b157a9c8ead2fce417076d1883f0811dcefd497727934c564e573f388ba`。

