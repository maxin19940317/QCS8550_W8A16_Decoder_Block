# Fixed T512 AV 整数块查表：真机逐码与整块 ABBA

## 状态与假设

路线为 `qnn_aligned_fixed_a16_v1`，场景为空 KV T512 prefill，随后运行位置 512 decode。
当前状态为 **性能候选**，不是已晋级默认。候选由
`-DDECODER_BLOCK_FIXED_T512_AV_BLOCK_LUT` 显式启用；control 与 candidate 的其余编译选项
相同，默认实现没有改变。

前一轮 profile 的 `AV_REQUANT_WORK` P50 为 304.649 ms，打包为 75.256 ms，HMX API 和读回
合计不足 1 ms。假设是将 HMX 两个 INT32 平面安全合并、应用逐码精确块查表，减少读回后的
标量重定标成本。若把 304.649 ms 完全消除，按先前 2518.192 ms 无 profile wall 粗算，
单段 Amdahl 上限约为 12.1%；这是跨采样轮次的乐观预算，不是硬件吞吐下界或收益预测。

## 身份与构建

- 代码基点：`9bfd71c9073678c23c8b47422ffba3dbc7bec99f`。工作树当时有既有修改；两臂使用
  完全相同的源文件哈希，源文件快照保存在归档中。
- 设备：QCS8550 / kalama，Android fingerprint
  `qti/kalama/kalama:13/TKQ1.231222.001/328:userdebug/test-keys`，transport 1；
  serial SHA-256 `8a8de823d5ed3e12746a62ef169bcf372be0ca44f0a1236abc35df05d96928e1`。
- Control 与 candidate 都是无 profile fixed T512 构建，启用 AV prefix、projection precompute /
  integer / cached、QK integer / block LUT、score LUT、SwiGLU integer、RoPE map / integer、
  parallel rows 和 FFN group 4。Candidate 只额外启用 AV block LUT。
- Control build identity SHA-256：
  `473a05c43fe78ae6cdff84b0db20bb8a0c1a3df731489a450f5125f9ab71c299`；
  host / skel SHA-256 分别为
  `a6c4dd43c01939d53ca2c56c109201b027567ae86c13388b8a01b9243881e0f0` /
  `57c3b6f9059ded28c7a719cf58954847bc01dfe40148f63fca3468573aa5b01c`。
- Candidate build identity SHA-256：
  `cb59b4344094402f5668c8684f3455a0ffad4b960d61a334bc8eadb0b70ac908`；
  host / skel SHA-256 分别为
  `77bc64ff6d4ee66d6cc853ffa72fb383b2c45fd1e6f25ab434a16efebc1c0512` /
  `3304b1b0cdc83ca6f161c8a69dde28242aaccd32d47ae0a137ecbbc470910d00`。

四项输入均与 `artifacts/manifest.sha256` 匹配：

| 输入 | SHA-256 |
| --- | --- |
| `fixed_weights.bin` | `3771207016ae778afb2869b1290a0511515f7f034a8107184d7b997d55c8d9af` |
| `fixed_t512.bin` | `b62aad82ac2179294170ccc34857b23219208c9a308cfb036328ab95c79f3d24` |
| `hidden_short.f32` | `500863dcc054381cf6a59ba56b7adc6210fb38b223b79ccdea5d6488f763724c` |
| `hidden_next.f32` | `59127fb893bf66db7e2de997426c8a692a3645a00c8904b5056e72fc985c5d41` |

## G3 真 HMX 逐码门

候选在固定 deterministic G3 fixture 上执行完整 8 个 64-row tile。Warm-up 与五次测量中，
QK、score、P16 各 `1,838,592` 码，AV `458,752` 码，所有差异计数均为零。AV 运行计数为：

| 计数 | 每次完整 G3 pass |
| --- | ---: |
| HVX 批量行 | 14,336 |
| INT64 scalar fallback 行 | 0 |
| LUT hit | 405,160 |
| LUT miss（精确整数计算回退） | 53,592 |

LUT hit 与 miss 合计覆盖全部 458,752 个 AV 码；范围外项保留原精确整数计算。两 worker
配置的 digest 一致。该 probe 的 A/B 是 worker 配置差异，不是 AV control/candidate 性能比较，
其时间不用于判断 LUT 收益。G3 归档 SHA-256 为
`a9ddaa934efbd0a2141945c02d09c6598868444975bdc231e1634659db6f9ba8`，并已随本报告总归档。

## 无 profile 整块 ABBA

运行顺序为 A1(control) → B1(candidate) → B2(candidate) → A2(control)。每次正式运行含 6 次
T512 调用；按既定协议丢弃 rep0 warm-up，取 rep1–5。只统计 `steps.tsv` 中 `L=0,T=512`
行的 `(end_ns-start_ns)/1e6`，即完整 fixed T512 batch-call wall；position 512 decode 单独记录，
不混入 T512 时间。

| Run | 臂 | P50 (ms) | 范围 (ms) |
| --- | --- | ---: | ---: |
| A1 | control | 2520.007 | 2497.772–2534.946 |
| B1 | candidate | 2325.764 | 2297.626–2345.949 |
| B2 | candidate | 2318.303 | 2299.816–2339.677 |
| A2 | control | 2510.558 | 2487.012–2528.745 |
| pooled，10 samples/臂 | control | 2515.283 | 2487.012–2534.946 |
| pooled，10 samples/臂 | candidate | 2323.338 | 2297.626–2345.949 |

Candidate pooled P50 减少 **191.945 ms（7.631%）**。两轮方向一致，pooled 样本范围不重叠。
全部 run 的调用 trace 均为 status 0、backend 2、workers 4；prefill 提交长度 512，后续 decode
长度 513。六类输出在 4 个 run、每 run 6 次 repetition 间均逐字节相同：

| 输出 | SHA-256 |
| --- | --- |
| prefill hidden | `662aed21368d3a99e46bc052cbfa63f389a9f1c8e9cfe9abc2885444f78ca74b` |
| prefill K | `39bc1f4f787305ce99703af7f04b9650c983d34bd89b29166256fa2639e4d1ca` |
| prefill V | `d76846c187db0a2d60a7ffe8c1097623ce6d3cf2c1f77be1ae3c33feb6e51ef0` |
| next hidden | `dc2b7069fda66f5777a71e2ed0555d97615a6f21a179b24d9fae119675aa25b7` |
| next K | `629bd1f5efc14b7dec76abdb690d8691798f04ff543081bf6d12f14ce8f45b9f` |
| next V | `73fb0f0555d55e95e71b6acdf5d952885297bfaa58ae430689fdc87277282fc4` |

设备未锁频，也没有取得 Q6/HMX active-time、有效 HMX 频率或同步 DDR 带宽。设备环境快照中
CPU policy 3 的频率状态在运行间变化；设备报告日期为 2025-01-07，设备时钟不作为可信时间源。
因此整块结果为 **ADVISORY**，不能据此推导 HMX 利用率、持续吞吐或模型质量。先前 profile
提供的 AV 重定标归因与本轮无 profile 整块 wall 属不同采样，不应相加或视为同次调用。

## 结论与边界

候选已通过真实 HMX G3 逐码检查、build/stack 检查和两轮无 profile 整块 ABBA，状态为
**性能候选**。本结果只覆盖 QCS8550 fixed T512，不外推到 short/long decode；也没有替代 QNN
正式 Q3 数值采集。T512 当前完整调用仍约为 2.32 s，远高于 45 ms 工程预算。默认路径保持不变；
晋级前仍需完整 QNN 数值/状态验收及后续回归。

复验归档：
`source/t512-av-block-lut-abba-20261217-evidence.tar.gz`，
SHA-256 `7a1cc05cd233228bafa90e5bfaed453860669d634835eb3bb5fec49faaa05f03`。
归档包含四轮原始 trace 与输出、设备/输入身份、control/candidate host 与 skel、build identity、
相关源文件快照、内部成员 SHA-256 清单及 G3 逐码归档。
