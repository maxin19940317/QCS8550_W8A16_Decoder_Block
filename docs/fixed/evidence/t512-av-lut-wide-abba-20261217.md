# Fixed T512 AV 宽域查表候选

## 问题与假设

路线为 `qnn_aligned_fixed_a16_v1`，场景为空 KV T512 prefill，随后运行 position 512
decode。候选开启 `-DDECODER_BLOCK_FIXED_T512_AV_LUT_WIDE`，将 AV block-LUT 半域从
16,384 扩到 32,768，保留域外精确 fallback。假设是减少 AV 重定标的精确 fallback；额外
常驻 LUT 为 64 KiB。该开关依赖 AV block-LUT，默认不启用。

## 逐码及 profile 诊断

真实 HMX G3 完整 8 个 64-row tile：QK、score、P16 各 1,838,592 码，AV 458,752 码，
所有 mismatch 为零。AV 为 14,336 个 batch rows、0 个 INT64 scalar rows；wide LUT 命中
457,447 码、精确 fallback 1,305 码，digest 一致。相较 16K LUT 的 405,160 hits /
53,592 misses，域外 fallback 数下降；这只是精确性及局部行为证据。

对 `report.txt` 只筛 `phase=measured` 的 rep0–4（独立 warm-up 行 `phase=warmup rep=0`
排除），按 ticks/19,200 转毫秒后取 P50。worker 1 / 4 的 wide G3 profile：

| Worker | AV pack P50（范围） | HMX+readback P50（范围） | AV requant P50（范围） |
| --- | ---: | ---: | ---: |
| 1 | 23.975（23.800–24.155） | 0.282（0.269–0.289） | 42.845（42.753–43.327） |
| 4 | 23.978（23.902–24.104） | 0.307（0.304–0.317） | 43.460（43.262–43.715） |

同类 16K G3 profile 曾测得 worker 1 / 4 的 AV requant P50 为 47.966 / 50.502 ms。
两轮不是交错配对测量，且 G3 是 turbo、非 AV-panel 探针；只能作为诊断观察，不能归因成
wide LUT 的完整调用收益或与 AV-panel profile 相加。

## 无 profile 整块 ABBA

Control 与 candidate 均为同一 AV-panel T512 栈，唯一差别为 wide LUT 开关。顺序 A1 →
B1 → B2 → A2；每轮 rep0 预热，统计 rep1–5 的 `L=0,T=512` 完整调用 wall，单位 ms。

| Run | 臂 | P50 | 范围 |
| --- | --- | ---: | ---: |
| A1 | control | 2016.009 | 1982.726–2017.406 |
| B1 | candidate | 2033.790 | 2002.432–2058.006 |
| B2 | candidate | 2022.713 | 2004.555–2043.177 |
| A2 | control | 2048.876 | 2014.742–2058.660 |
| pooled，10 samples/臂 | control | 2017.054 | 1982.726–2058.660 |
| pooled，10 samples/臂 | candidate | 2029.972 | 2002.432–2058.006 |

Candidate pooled P50 慢 12.918 ms（0.640%），样本范围重叠；设备未锁频，结果为 ADVISORY。
四轮 status 均为 0、backend 2、workers 4；prefill / next 长度为 512 / 513。所有输出哈希
在 36 组 repetition 间一致：prefill hidden
`662aed21368d3a99e46bc052cbfa63f389a9f1c8e9cfe9abc2885444f78ca74b`，prefill K
`39bc1f4f787305ce99703af7f04b9650c983d34bd89b29166256fa2639e4d1ca`，prefill V
`d76846c187db0a2d60a7ffe8c1097623ce6d3cf2c1f77be1ae3c33feb6e51ef0`；next hidden
`dc2b7069fda66f5777a71e2ed0555d97615a6f21a179b24d9fae119675aa25b7`，next K
`629bd1f5efc14b7dec76abdb690d8691798f04ff543081bf6d12f14ce8f45b9f`，next V
`73fb0f0555d55e95e71b6acdf5d952885297bfaa58ae430689fdc87277282fc4`。

## 结论与边界

状态：**不确定**（未晋级）。wide LUT 通过真实 HMX 逐码检查并显著减少 G3 fallback，但
完整调用 ABBA 没有显示收益，故保留为显式实验开关，不作为性能优化默认。profile G3 和
无 profile T512 wall 的计时边界不同；没有可比的持续 HMX 吞吐、active-time、有效频率或
同步 DDR 带宽测量，不能推断硬件利用率或其他场景表现。

构建身份：control / candidate build identity SHA-256 分别为
`1cac66ca456b2e1c7d8468b0fd3e8c4229f4e029af7aa9b914dee906bcd099b2` /
`84b9c2b0f2dc16523a0b9cd806694c80469e669a31e29b6ab4cba3e130a38064`。复验归档
`source/t512-av-lut-wide-abba-20261217-evidence.tar.gz`，SHA-256
`d2a582d1ca4eb9873f9dfe32ef6e1e0040d3375cb36ab8ac7ab829aa05dfcc2f`；其中包含 ABBA 原始
run、build/host/skel、G3 原始证据及内部成员哈希清单。
